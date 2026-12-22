"""Build an MLM catalog and optionally round-trip an RCF model with embedded metadata."""

import argparse
import logging
from pathlib import Path

import pystac
import torch
import yaml
from stac_model.schema import MLModelProperties

from geo_eval_harness.config.presets import NORMALIZATIONS, build_model, resolve_run_config
from geo_eval_harness.config.run import RunConfig
from geo_eval_harness.config.schema import InputConfig, ModelConfig
from geo_eval_harness.datasets import get_bench_dataset_class
from geo_eval_harness.mlm import list_mlm_models, model_to_stac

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


def package_rcf(config: RunConfig, item: pystac.Item, output: Path) -> None:
    """Verify real inference and a PT2 round trip with MLM metadata embedded."""
    from stac_model.torch.export import save
    from torch.export.pt2_archive._package import load_pt2

    dataset = config.datasets[0]
    effective, preset = resolve_run_config(config, dataset)
    bands = get_bench_dataset_class(dataset).resolve_band_specs(effective.input.bands)
    model = build_model(
        preset, bands=bands, normalization=NORMALIZATIONS[effective.input.normalization]
    ).eval()
    shape = item.properties["mlm:input"][0]["input"]["shape"]
    inputs = torch.rand(2, *shape[1:], generator=torch.Generator().manual_seed(7))
    with torch.inference_mode():
        expected = model(inputs)
    assert list(expected.shape) == [2, item.properties["mlm:output"][0]["result"]["shape"][1]]
    item.properties["mlm:total_parameters"] = sum(p.numel() for p in model.parameters())
    item.properties["mlm:framework_version"] = torch.__version__
    metadata = MLModelProperties.model_validate(item.properties)
    archive_path = output / "rcf.pt2"
    save(
        output_file=archive_path,
        input_shape=shape,
        model=model,
        metadata=metadata,
        device="cpu",
        dtype=torch.float32,
        aoti_compile_and_package=False,
    )
    archive = load_pt2(archive_path)
    stored = MLModelProperties.model_validate(
        yaml.safe_load(archive.extra_files["mlm-metadata"])["properties"]
    )
    assert stored.model_dump(mode="json") == metadata.model_dump(mode="json")
    with torch.inference_mode():
        torch.testing.assert_close(archive.exported_programs["model"].module()(inputs), expected)
    item.add_asset(
        "export",
        pystac.Asset(
            href=archive_path.resolve().as_uri(),
            media_type="application/octet-stream",
            roles=["mlm:model", "mlm:weights"],
            extra_fields={"mlm:artifact_type": "torch.export.save"},
        ),
    )
    logger.info("RCF inference and embedded-metadata PT2 round trip succeeded: %s", archive_path)


def main() -> None:
    """Generate source-backed definitions without downloading datasets or weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--package-rcf", action="store_true", help="Run RCF and verify PT2 packaging."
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
            input=InputConfig(bands=bands, image_size=16 if name == "rcf" else 224),
        )
        item = model_to_stac(
            config, dataset, **({"source_root": args.source_root} if args.source_root else {})
        )
        if args.package_rcf and name == "rcf":
            package_rcf(config, item, args.output)
        MLModelProperties.model_validate(item.properties)
        if args.validate_online:
            item.validate()
        catalog.add_item(item)
        logger.info("Resolved %s: %s", name, item.properties["mlm:input"][0]["input"]["shape"])
    catalog.normalize_hrefs(str(args.output.resolve()))
    catalog.save(catalog_type=pystac.CatalogType.SELF_CONTAINED)


if __name__ == "__main__":
    main()
