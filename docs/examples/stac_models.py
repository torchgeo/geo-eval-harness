"""Build an MLM catalog and optionally round-trip a model with embedded metadata."""

import argparse
import logging
from pathlib import Path

import pystac
import torch
import yaml
from torch.export.pt2_archive._package import load_pt2

from geo_eval_harness.config.presets import NORMALIZATIONS, build_model, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.mlm import (
    GeoEvalMLModelProperties,
    export_model_to_pt2,
    list_mlm_models,
    model_to_stac,
)

logger = logging.getLogger(__name__)

EXAMPLES = (
    ("rcf", "eurosat", "rgb"),
    ("timm/resnet50", "eurosat", "rgb"),
    ("torchgeo/resnet18_s2rgb_moco", "eurosat", "rgb"),
    ("torchgeo/resnet50_s1_all_decur", "eurosat-sar", "all"),
    ("torchgeo/dofa_base", "eurosat", "all"),
    ("terratorch/terramind_v1_base", "eurosat", "all"),
    ("terratorch/terramind_v1_base_rgb", "eurosat", "rgb"),
    ("terratorch/terramind_v1_base_s1", "eurosat-sar", "all"),
)


def package_model(config: RunConfig, item: pystac.Item, output: Path) -> None:
    """Verify inference and a PT2 metadata round trip for one annotated model."""
    dataset = config.datasets[0]
    effective, preset = resolve_run_config(config, dataset)
    bands = get_bench_dataset_class(dataset).resolve_band_specs(effective.input.bands)
    model = build_model(
        preset, bands=bands, normalization=NORMALIZATIONS[effective.input.normalization]
    ).eval()
    shape = item.properties["mlm:input"][0]["input"]["shape"]
    dimensions = [dimension if dimension > 0 else 224 for dimension in shape[1:]]
    inputs = torch.rand(2, *dimensions, generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        expected = model(inputs)
    output_size = item.properties["mlm:output"][0]["result"]["shape"][1]
    assert output_size == -1 or expected.shape == (2, output_size)
    archive_path = output / f"{config.model.name.replace('/', '--')}.pt2"
    export_model_to_pt2(item, model, archive_path)
    metadata = GeoEvalMLModelProperties.model_validate(item.properties)
    archive = load_pt2(archive_path)
    stored = GeoEvalMLModelProperties.model_validate(
        yaml.safe_load(archive.extra_files["mlm-metadata"])["properties"]
    )
    assert stored.model_dump(mode="json") == metadata.model_dump(mode="json")
    with torch.inference_mode():
        torch.testing.assert_close(archive.exported_programs["model"].module()(inputs), expected)
    logger.info("Model inference and embedded-metadata PT2 round trip succeeded: %s", archive_path)


def main() -> None:
    """Generate source-backed definitions and optionally package one model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--package-model",
        choices=[name for name, _, _ in EXAMPLES],
        help="Export this model and verify the PT2 metadata round trip.",
    )
    parser.add_argument(
        "--validate-online",
        action="store_true",
        help="Fetch and validate all declared JSON Schemas.",
    )
    parser.add_argument(
        "--source-root", help="Raw repository URL including a branch, tag, or commit."
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    logger.info("Reviewed presets: %s", list_mlm_models())
    args.output.mkdir(parents=True, exist_ok=True)
    catalog = pystac.Catalog(
        id="geo-eval-harness-models",
        description="Initial feature-extractor definitions. Datasets are evaluation contexts.",
    )
    for name, dataset, bands in EXAMPLES:
        config = RunConfig(
            model=ModelConfig(name=name),
            datasets=[dataset],
            input=InputConfig(bands=bands),
        )
        item = model_to_stac(
            config, dataset, **({"source_root": args.source_root} if args.source_root else {})
        )
        if args.package_model == name:
            package_model(config, item, args.output)
        GeoEvalMLModelProperties.model_validate(item.properties)
        if args.validate_online:
            item.validate()
        catalog.add_item(item)
        logger.info("Resolved %s: %s", name, item.properties["mlm:input"][0]["input"]["shape"])
    catalog.normalize_hrefs(str(args.output.resolve()))
    catalog.save(catalog_type=pystac.CatalogType.SELF_CONTAINED)


if __name__ == "__main__":
    main()
