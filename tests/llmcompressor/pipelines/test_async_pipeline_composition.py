# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from copy import deepcopy

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import offload_module, update_offload_parameter
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, LlamaConfig

from llmcompressor.entrypoints.oneshot import Oneshot
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
from tests.testing_utils import torchrun


class _IncrementWeights(Modifier):
    increment: float = 1.0

    def on_initialize(self, state, **kwargs):
        return True

    def on_sequential_epoch_end(self, state, event, modules, **kwargs):
        with torch.no_grad():
            for module in modules.values():
                if "weight" in module._parameters:
                    update_offload_parameter(
                        module, "weight", module.weight + self.increment
                    )


@pytest.fixture
def composition_model(tmp_path):
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
    )
    config.save_pretrained(tmp_path / "source")
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
    model.config.name_or_path = str(tmp_path / "source")
    return model


@pytest.mark.parametrize("streaming_save", [False, True])
@pytest.mark.parametrize("disk_offload", [False, True])
@pytest.mark.parametrize(
    "pipeline,passes",
    [
        ("sequential", (True,)),
        ("basic", (True,)),
        (None, (True,)),
        ("datafree", (False,)),
        (None, (False,)),
        ("independent", (True, True)),
        ("independent", (False, True)),
        ("independent", (True, False)),
        ("independent", (False, False)),
    ],
)
def test_only_final_sequential_pass_streams_checkpoint(
    tmp_path,
    monkeypatch,
    composition_model,
    pipeline,
    passes,
    disk_offload,
    streaming_save,
):
    model = composition_model
    original = model.model.layers[0].self_attn.q_proj.weight.detach().cpu().clone()
    if disk_offload:
        (tmp_path / "offload").mkdir()
        for module in model.modules():
            if module._parameters:
                offload_module(
                    module,
                    onload_device="cpu",
                    offload_device="disk",
                    offload_dir=tmp_path / "offload",
                )
    writes = []
    write_tensor = AsyncWriter.write_tensor

    def record_write(self, name, tensor, **kwargs):
        writes.append(self.checkpoint_writes_enabled)
        return write_tensor(self, name, tensor, **kwargs)

    monkeypatch.setattr(AsyncWriter, "write_tensor", record_write)
    output_dir = tmp_path / "checkpoint"
    modifiers = [
        _IncrementWeights(requires_calibration_data=needs_data, increment=index + 1)
        for index, needs_data in enumerate(passes)
    ]
    run = Oneshot(
        model=model,
        processor=object(),
        recipe=modifiers,
        pipeline=pipeline,
        # Data-free final passes keep their ordinary compression/save behavior.
        layerwise_compression=passes[-1],
        streaming_save=streaming_save,
        output_dir=str(output_dir),
    )
    data = DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
    try:
        run.apply_recipe_modifiers(data)
        expected = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        torch.testing.assert_close(
            expected["model.layers.0.self_attn.q_proj.weight"],
            original + sum(range(1, len(passes) + 1)),
        )
        checkpoint_ready = streaming_save and passes[-1]
        assert run.async_writer.checkpoint_ready is checkpoint_ready
        assert any(writes) is checkpoint_ready
        if not any(passes):
            assert writes == []
        if disk_offload and streaming_save and passes == (True, True):
            first_checkpoint_write = writes.index(True)
            assert first_checkpoint_write > 0
            assert all(writes[first_checkpoint_write:])

        model.save_pretrained(output_dir, _async_writer=run.async_writer)
        index = output_dir / "model.safetensors.index.json"
        assert index.exists() is checkpoint_ready
        if checkpoint_ready:
            assert set(json.loads(index.read_text())["weight_map"]) == set(expected)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if run.async_writer is not None:
            run.async_writer.abort()


@pytest.mark.parametrize("pipeline", ["sequential", "basic", "independent", None])
def test_final_sequential_checkpoint_requires_layerwise_compression(
    tmp_path, composition_model, pipeline
):
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=[_IncrementWeights(requires_calibration_data=True)],
        pipeline=pipeline,
        streaming_save=True,
        layerwise_compression=False,
        output_dir=str(tmp_path / "checkpoint"),
    )
    try:
        with pytest.raises(ValueError, match="layerwise_compression=True"):
            run.apply_recipe_modifiers(
                DataLoader(
                    [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
                )
            )
    finally:
        if run.async_writer is not None:
            run.async_writer.abort()


@pytest.mark.parametrize("final_needs_data", [False, True])
@pytest.mark.parametrize("streaming_save", [False, True])
def test_transform_then_quantization_saves_final_weights(
    tmp_path, composition_model, final_needs_data, streaming_save
):
    from tests.llmcompressor.pipelines.test_transform_quantization import (
        _make_quantizer,
        _make_transform,
    )

    quantizer = (
        _make_quantizer("GPTQ")
        if final_needs_data
        else QuantizationModifier(
            config_groups={
                "group_0": {
                    "targets": ["model.layers.0.self_attn.q_proj"],
                    "weights": {"num_bits": 4, "strategy": "channel"},
                }
            }
        )
    )
    output_dir = tmp_path / "checkpoint"
    run = Oneshot(
        model=composition_model,
        processor=object(),
        recipe=[_make_transform("SmoothQuant"), quantizer],
        pipeline="independent",
        layerwise_compression=True,
        streaming_save=streaming_save,
        output_dir=str(output_dir),
    )
    try:
        run.apply_recipe_modifiers(
            DataLoader([{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None)
        )
        assert run.async_writer.checkpoint_ready is (
            streaming_save and final_needs_data
        )
        run.model.save_pretrained(output_dir, _async_writer=run.async_writer)
        saved = {}
        for shard in output_dir.glob("*.safetensors"):
            saved.update(load_file(shard))
        expected = {
            name: tensor.detach().cpu().clone()
            for name, tensor in run.model.state_dict().items()
        }
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    finally:
        if run.async_writer is not None:
            run.async_writer.abort()


@torchrun(world_size=2)
def test_distributed_wrappers_share_final_checkpoint_policy(
    tmp_path, composition_model
):
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo")
    directories = [str(tmp_path) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(directories, src=0)
    from pathlib import Path

    for index, (pipeline, passes) in enumerate(
        [
            ("basic", (True,)),
            ("independent", (True, True)),
            ("independent", (False, True)),
            ("independent", (True, False)),
        ]
    ):
        model = deepcopy(composition_model)
        output_dir = Path(directories[0]) / f"checkpoint-{index}"
        run = Oneshot(
            model=model,
            processor=object(),
            pipeline=pipeline,
            recipe=[
                _IncrementWeights(requires_calibration_data=needs_data)
                for needs_data in passes
            ],
            layerwise_compression=passes[-1],
            streaming_save=True,
            output_dir=str(output_dir),
        )
        try:
            run.apply_recipe_modifiers(
                DataLoader(
                    [{"input_ids": torch.tensor([[1, 2, 3, 4]])}], batch_size=None
                )
            )
            assert run.async_writer.checkpoint_ready is passes[-1]
            expected = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            model.save_pretrained(output_dir, _async_writer=run.async_writer)
            assert (output_dir / "model.safetensors.index.json").exists() is passes[-1]
            saved = {}
            for shard in output_dir.glob("*.safetensors"):
                saved.update(load_file(shard))
            torch.testing.assert_close(saved, expected, rtol=0, atol=0)
        finally:
            if run.async_writer is not None:
                run.async_writer.abort()
