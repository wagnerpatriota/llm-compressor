from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
from compressed_tensors.utils import patch_attr
from loguru import logger
from torch.utils.data.dataloader import DataLoader

from llmcompressor.core import active_session
from llmcompressor.pipelines.registry import CalibrationPipeline

if TYPE_CHECKING:
    from llmcompressor.args.dataset_arguments import DatasetArguments
    from llmcompressor.pipelines.sequential.async_writer import AsyncWriter
    from llmcompressor.pipelines.sequential.restructure import RestructureHandler

__all__ = ["IndependentPipeline"]


@CalibrationPipeline.register("independent")
class IndependentPipeline(CalibrationPipeline):
    @staticmethod
    def __call__(
        model: torch.nn.Module,
        dataloader: DataLoader,
        dataset_args: "DatasetArguments",
        restructure_handler: "RestructureHandler",
        async_writer: "AsyncWriter | None" = None,
    ):
        """
        Data pipeline where each modifier is assigned its own calibration epoch and data
        pipeline

        :param model: model being calibrated
        :param dataloader: loads data for calibration
        :param dataset_args: dataset arguments relevant to pipelines
        :param restructure_handler: handler prepared before modifier initialization
        :param async_writer: shared writer; only the final modifier pass may emit
            checkpoint tensors
        """
        _logger = logger.patch(lambda r: r.update(function="IndependentPipeline"))

        session = active_session()
        modifiers = session.lifecycle.recipe.modifiers
        with patch_attr(session.lifecycle.recipe, "modifiers", None):
            for index, modifier in enumerate(modifiers):
                mod_type = type(modifier).__name__
                session.lifecycle.recipe.modifiers = [modifier]
                pipeline = CalibrationPipeline.from_modifiers([modifier])
                pipeline_name = pipeline.__class__.__name__
                _logger.info(f"Inferred `{pipeline_name}` for `{mod_type}`")

                intermediate = index < len(modifiers) - 1
                # Later modifiers need real weights; initialized quantization
                # schemes must not cause an earlier transform to pack them.
                with (
                    async_writer.offload_only()
                    if intermediate and async_writer is not None
                    else nullcontext(),
                    patch_attr(dataset_args, "layerwise_compression", False)
                    if intermediate
                    else nullcontext(),
                ):
                    pipeline(
                        model,
                        dataloader,
                        dataset_args,
                        restructure_handler,
                        async_writer=async_writer,
                    )

                # restore modifiers on exit so model can be compressed based on recipe
