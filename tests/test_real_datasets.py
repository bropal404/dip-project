# OWNER: Gopal
"""Real-image sets: mask/crop helpers, ground-truth region metrics (no downloads)."""

import numpy as np
import pytest
from PIL import Image

from evaluation import experiments
from evaluation.metrics import mask_psnr, mask_ssim, psnr, y_psnr
from scripts import real_datasets as rd


def test_box_mask_paints_in_order_and_clips():
    mask = rd.box_mask((10, 12), [(-5, -5, 4, 4, rd.TEXT), (2, 2, 30, 6, rd.PICTURE)])
    assert mask.dtype == np.uint8 and mask.shape == (10, 12)
    assert mask[0, 0] == rd.TEXT and mask[3, 3] == rd.PICTURE  # later box wins
    assert mask[5, 11] == rd.PICTURE and mask[6, 11] == rd.BACKGROUND  # clipped, y1 exclusive
    assert mask[9, 0] == rd.BACKGROUND


def test_box_mask_ignores_empty_boxes():
    assert not rd.box_mask((4, 4), [(3, 3, 3, 3, rd.TEXT), (10, 10, 20, 20, rd.TEXT)]).any()


@pytest.mark.parametrize("shape", [(2000, 3000, 3), (500, 4000, 3), (300, 200, 3)])
def test_centre_crop_size_and_position(shape):
    img = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
    crop, x0, y0 = rd.centre_crop(img, 1024)
    h, w = min(shape[0], 1024), min(shape[1], 1024)
    assert crop.shape == (h, w, 3)
    assert (x0, y0) == ((shape[1] - w) // 2, (shape[0] - h) // 2)
    np.testing.assert_array_equal(crop, img[y0 : y0 + h, x0 : x0 + w])


def test_selection_lists_are_pinned_and_disjoint():
    for table in (rd.FUNSD_IMAGES, rd.DOCLAYNET_PAGES, rd.SCREENSPOT_IMAGES):
        splits = [key[0] for key in table]
        assert set(splits) == {"calibration", "test"}
        assert all(len(d) == 64 and int(d, 16) >= 0 for d in table.values())
        assert len(set(table.values())) == len(table)  # no image twice (across splits too)
    assert sum(k[0] == "test" for k in rd.FUNSD_IMAGES) == 50
    assert sum(k[0] == "test" for k in rd.DOCLAYNET_PAGES) == 30
    assert sum(k[0] == "test" for k in rd.SCREENSPOT_IMAGES) == 30


def test_check_rejects_wrong_bytes():
    with pytest.raises(ValueError, match="SHA-256"):
        rd._check(b"abc", "0" * 64, "x")


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)
    b = np.clip(a.astype(int) + rng.integers(-6, 7, a.shape), 0, 255).astype(np.uint8)
    return a, b


def test_mask_psnr_full_mask_equals_y_psnr_and_empty_is_none():
    a, b = _pair()
    full = np.ones(a.shape[:2], bool)
    assert mask_psnr(a, b, full) == pytest.approx(y_psnr(a, b))
    assert mask_psnr(a, b, ~full) is None
    assert mask_ssim(a, b, ~full) is None
    half = np.zeros(a.shape[:2], bool)
    half[:16] = True
    assert mask_psnr(a, b, half) == pytest.approx(y_psnr(a[:16], b[:16]))
    assert psnr(a, a) == float("inf")


def test_mask_metrics_reject_wrong_shape():
    a, b = _pair()
    with pytest.raises(ValueError):
        mask_psnr(a, b, np.ones((8, 8), bool))
    with pytest.raises(ValueError):
        mask_ssim(a, b, np.ones((8, 8), bool))


def test_load_regions_validates(tmp_path):
    assert experiments.load_regions("", (4, 4)) is None
    good = tmp_path / "m.png"
    Image.fromarray(np.array([[0, 1], [2, 1]], np.uint8)).save(good)
    assert experiments.load_regions(str(good), (2, 2)).tolist() == [[0, 1], [2, 1]]
    with pytest.raises(ValueError, match="is"):
        experiments.load_regions(str(good), (3, 3))
    bad = tmp_path / "bad.png"
    Image.fromarray(np.array([[0, 7]], np.uint8)).save(bad)
    with pytest.raises(ValueError, match="unknown labels"):
        experiments.load_regions(str(bad), (1, 2))


def test_evaluate_image_config_reports_region_columns(tmp_path):
    a, _ = _pair(1)
    img = tmp_path / "img.png"
    Image.fromarray(a).save(img)
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[:, :20] = 1  # text left half, background right half, no picture
    mpath = tmp_path / "mask.png"
    Image.fromarray(mask).save(mpath)
    job = {
        "row": {"path": str(img), "category": "mixed_page", "split": "test",
                "reference": "", "regions": str(mpath)},
        "name": "fixed", "spec": {"mode": "fixed", "params": {}}, "shared": {},
        "qualities": [50], "target_bpps": [], "ocr_upscale": 1,
    }  # fmt: skip
    (row,) = experiments.evaluate_image_config(job)
    assert row["psnr_gt_text"] is not None and row["psnr_gt_background"] is not None
    assert row["psnr_gt_picture"] is None and row["ssim_gt_picture"] is None
    assert set(experiments.RESULT_COLUMNS) >= {k for k in row if k.startswith(("psnr_gt", "ssim_gt"))}
