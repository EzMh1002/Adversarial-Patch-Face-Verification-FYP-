"""Unit tests that run without FaceNet, a dataset or the inpainting models.

    python -m unittest discover -s tests

These cover the parts of the pipeline where a silent error would corrupt the
reported results: metric arithmetic, patch placement and mask geometry, and the
localisation post-processing.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fyp_ums import config, detectors, metrics, patches  # noqa: E402


class TestVerificationMetrics(unittest.TestCase):
    def test_threshold_separates_perfectly_separable_distances(self):
        distances = [0.2, 0.3, 0.9, 1.4]
        labels = [1, 1, 0, 0]
        threshold, accuracy = metrics.select_threshold(distances, labels)
        self.assertEqual(accuracy, 1.0)
        self.assertTrue(0.3 < threshold < 0.9)

    def test_confusion_counts(self):
        result = metrics.confusion([0.1, 0.9, 0.2, 1.5], [1, 1, 0, 0], 0.5)
        self.assertEqual((result["tp"], result["fn"]), (1, 1))
        self.assertEqual((result["fp"], result["tn"]), (1, 1))
        self.assertAlmostEqual(result["accuracy"], 0.5)

    def test_roc_auc_uses_negated_distance(self):
        # Genuine pairs must have the smaller distances for a perfect AUC.
        auc = metrics.roc_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0])
        self.assertAlmostEqual(auc, 1.0)

    def test_tar_at_far_respects_the_far_budget(self):
        genuine = [0.1] * 10
        impostor = [0.5] * 100
        tar = metrics.tar_at_far(genuine + impostor, [1] * 10 + [0] * 100, 0.01)
        self.assertAlmostEqual(tar, 1.0)

    def test_attack_success_rate_counts_only_clean_correct_pairs(self):
        rate = metrics.attack_success_rate([True, True, False], [False, True, False])
        self.assertAlmostEqual(rate, 0.5)

    def test_wilson_interval_brackets_the_estimate(self):
        low, high = metrics.wilson_interval(491, 540)
        self.assertLess(low, 491 / 540)
        self.assertGreater(high, 491 / 540)
        self.assertLess(high - low, 0.10)


class TestMaskMetrics(unittest.TestCase):
    def test_identical_masks_score_one(self):
        mask = np.zeros((50, 50), dtype=np.uint8)
        mask[10:20, 10:20] = 255
        scores = metrics.mask_metrics(mask, mask)
        for key in ("iou", "precision", "recall", "f1", "localization_recall"):
            self.assertAlmostEqual(scores[key], 1.0)

    def test_disjoint_masks_score_zero(self):
        a = np.zeros((50, 50), dtype=np.uint8); a[0:10, 0:10] = 255
        b = np.zeros((50, 50), dtype=np.uint8); b[30:40, 30:40] = 255
        scores = metrics.mask_metrics(a, b)
        self.assertEqual(scores["iou"], 0.0)
        self.assertEqual(scores["localization_recall"], 0.0)

    def test_half_overlap_iou(self):
        truth = np.zeros((50, 50), dtype=np.uint8); truth[0:10, 0:10] = 255
        predicted = np.zeros((50, 50), dtype=np.uint8); predicted[0:10, 0:5] = 255
        scores = metrics.mask_metrics(predicted, truth)
        self.assertAlmostEqual(scores["recall"], 0.5)
        self.assertAlmostEqual(scores["precision"], 1.0)
        self.assertAlmostEqual(scores["iou"], 0.5)


class TestPatchApplication(unittest.TestCase):
    def test_patch_size_is_relative_to_the_face_box(self):
        with tempfile.TemporaryDirectory() as workspace:
            workspace = Path(workspace)
            image_path = workspace / "face.png"
            Image.fromarray(
                np.full((250, 250, 3), 128, dtype=np.uint8)).save(image_path)
            patch_path = workspace / "patch.png"
            Image.fromarray(
                np.full((150, 150, 3), 255, dtype=np.uint8)).save(patch_path)

            face_box = (50, 50, 150, 170)  # 100 px wide
            info = patches.apply_patch(
                image_path, patch_path, face_box, "large", "forehead",
                workspace / "out.png", workspace / "mask.png")

            expected = round(config.PATCH_SIZES["large"] * 100)
            self.assertEqual(info["patch_pixels"], expected)

            mask = np.array(Image.open(workspace / "mask.png").convert("L"))
            self.assertEqual(int((mask > 127).sum()), expected * expected)

    def test_mask_matches_where_the_patch_was_pasted(self):
        with tempfile.TemporaryDirectory() as workspace:
            workspace = Path(workspace)
            image_path = workspace / "face.png"
            Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8)).save(image_path)
            patch_path = workspace / "patch.png"
            Image.fromarray(
                np.full((50, 50, 3), 255, dtype=np.uint8)).save(patch_path)

            patches.apply_patch(
                image_path, patch_path, (40, 40, 140, 160), "medium", "cheek",
                workspace / "out.png", workspace / "mask.png")

            out = np.array(Image.open(workspace / "out.png").convert("L"))
            mask = np.array(Image.open(workspace / "mask.png").convert("L")) > 127
            # Every bright pixel is inside the mask and vice versa.
            self.assertTrue((out[mask] == 255).all())
            self.assertTrue((out[~mask] == 0).all())

    def test_noise_patch_keeps_its_variance_after_rescaling(self):
        """Bicubic downscaling would average a noise patch into a flat block."""
        with tempfile.TemporaryDirectory() as workspace:
            workspace = Path(workspace)
            image_path = workspace / "face.png"
            Image.fromarray(np.full((250, 250, 3), 100, dtype=np.uint8)).save(image_path)
            rng = np.random.default_rng(0)
            patch_path = workspace / "patch.png"
            Image.fromarray(patches._noise_patch(150, rng)).save(patch_path)

            patches.apply_patch(
                image_path, patch_path, (50, 50, 150, 170), "small", "forehead",
                workspace / "out.png", workspace / "mask.png")

            out = np.array(Image.open(workspace / "out.png").convert("L"))
            mask = np.array(Image.open(workspace / "mask.png").convert("L")) > 127
            self.assertGreater(out[mask].std(), 40.0)


class TestLocalisationPostProcessing(unittest.TestCase):
    def _params(self, **overrides):
        return config.EntropyParams(**overrides)

    def test_search_region_follows_the_face_box(self):
        params = self._params(restrict_to_face=True, face_box_margin=0.0)
        region = detectors.search_region((250, 250), (50, 60, 150, 200), params)
        self.assertEqual(region, (60, 200, 50, 150))

    def test_search_region_is_whole_image_when_unrestricted(self):
        params = self._params(restrict_to_face=False)
        region = detectors.search_region((250, 250), (50, 60, 150, 200), params)
        self.assertEqual(region, (0, 250, 0, 250))

    def test_highest_response_region_is_selected_over_the_largest(self):
        heat = np.zeros((100, 100), dtype=np.float32)
        binary = np.zeros((100, 100), dtype=np.uint8)
        # Large but weak region.
        binary[5:45, 5:45] = 1
        heat[5:45, 5:45] = 0.3
        # Small but strong region.
        binary[60:80, 60:80] = 1
        heat[60:80, 60:80] = 0.95

        params = self._params(region_selection="response", fill_bounding_box=False,
                              min_region_fraction=0.0, max_region_fraction=1.0)
        chosen = detectors._select_region(binary, heat, params) > 127
        self.assertTrue(chosen[70, 70])
        self.assertFalse(chosen[20, 20])

        params = self._params(region_selection="largest", fill_bounding_box=False,
                              min_region_fraction=0.0, max_region_fraction=1.0)
        chosen = detectors._select_region(binary, heat, params) > 127
        self.assertTrue(chosen[20, 20])

    def test_bounding_box_fill_closes_a_ragged_region(self):
        heat = np.zeros((100, 100), dtype=np.float32)
        binary = np.zeros((100, 100), dtype=np.uint8)
        binary[30:50, 30:50] = 1
        binary[35:45, 35:45] = 0  # hole in the middle
        heat[30:50, 30:50] = 0.9

        params = self._params(fill_bounding_box=True, min_region_fraction=0.0,
                              max_region_fraction=1.0)
        chosen = detectors._select_region(binary, heat, params) > 127
        self.assertTrue(chosen[40, 40])
        self.assertEqual(int(chosen.sum()), 20 * 20)

    def test_regions_outside_the_area_bounds_are_rejected(self):
        heat = np.full((100, 100), 0.9, dtype=np.float32)
        binary = np.zeros((100, 100), dtype=np.uint8)
        binary[0:2, 0:2] = 1  # far too small
        params = self._params(min_region_fraction=0.01, max_region_fraction=0.4)
        self.assertEqual(int(detectors._select_region(binary, heat, params).sum()), 0)


if __name__ == "__main__":
    unittest.main()


class EmbeddingCacheTest(unittest.TestCase):
    """The embedding cache must not change any result.

    FaceNetVerifier is not constructed here: building it would download and
    load 107 MB of weights. The caching logic lives in embed/detect_box and is
    exercised against a stand-in whose uncached methods are counted, which is
    the part that could go wrong.
    """

    def _verifier(self):
        from fyp_ums.facenet import FaceNetVerifier

        stub = FaceNetVerifier.__new__(FaceNetVerifier)
        stub._embedding_cache = {}
        stub._box_cache = {}
        stub.cache_hits = 0
        stub.cache_misses = 0
        stub.calls = []

        def fake_embed(path):
            stub.calls.append(path)
            return np.frombuffer(
                Path(path).read_bytes().ljust(8, b"\0")[:8], dtype=np.uint8
            ).astype(np.float64)

        stub._embed_uncached = fake_embed
        return stub

    def test_repeated_reads_return_the_same_vector_and_compute_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "face.bin"
            path.write_bytes(b"original")

            verifier = self._verifier()
            first = verifier.embed(path)
            for _ in range(5):
                np.testing.assert_array_equal(verifier.embed(path), first)

            self.assertEqual(len(verifier.calls), 1)
            self.assertEqual(verifier.cache_misses, 1)
            self.assertEqual(verifier.cache_hits, 5)

    def test_rewriting_the_file_invalidates_the_entry(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "face.bin"
            path.write_bytes(b"original")

            verifier = self._verifier()
            before = verifier.embed(path)

            time.sleep(0.01)
            path.write_bytes(b"repaired")
            os.utime(path, None)
            after = verifier.embed(path)

            self.assertEqual(len(verifier.calls), 2)
            self.assertFalse(np.array_equal(before, after))

    def test_a_missing_face_is_remembered_as_a_failure(self):
        from fyp_ums.facenet import FaceNotFoundError

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "face.bin"
            path.write_bytes(b"x")

            verifier = self._verifier()
            attempts = []

            def always_fails(image_path):
                attempts.append(image_path)
                raise FaceNotFoundError("no face")

            verifier._embed_uncached = always_fails

            for _ in range(3):
                with self.assertRaises(FaceNotFoundError):
                    verifier.embed(path)

            self.assertEqual(len(attempts), 1)


class ClusteredIntervalTest(unittest.TestCase):
    """The patched evaluation reuses the same source pairs across conditions.

    A Wilson interval on the row count treats those repeats as independent
    evidence. These check that the clustered interval does not.
    """

    def test_repeating_each_pair_does_not_narrow_the_interval(self):
        rng = np.random.default_rng(0)
        outcomes = rng.random(20) < 0.9
        pair_ids = np.arange(20)

        once_low, once_high = metrics.clustered_interval(outcomes, pair_ids)
        # The same 20 pairs, each measured under 27 conditions.
        many = np.repeat(outcomes, 27)
        many_ids = np.repeat(pair_ids, 27)
        many_low, many_high = metrics.clustered_interval(many, many_ids)

        self.assertAlmostEqual(once_high - once_low, many_high - many_low, places=6)

        wilson_low, wilson_high = metrics.wilson_interval(int(many.sum()), many.size)
        self.assertLess(wilson_high - wilson_low, (many_high - many_low) / 2,
                        "Wilson on the row count should be far too narrow here")

    def test_it_brackets_the_observed_accuracy(self):
        outcomes = np.array([True] * 17 + [False] * 3)
        low, high = metrics.clustered_interval(outcomes, np.arange(20))
        self.assertLessEqual(low, 0.85)
        self.assertGreaterEqual(high, 0.85)

    def test_it_is_deterministic(self):
        outcomes = np.array([True] * 12 + [False] * 8)
        ids = np.arange(20)
        self.assertEqual(metrics.clustered_interval(outcomes, ids),
                         metrics.clustered_interval(outcomes, ids))


class TuningTest(unittest.TestCase):
    def test_selection_maximises_the_worst_patch_type_not_the_mean(self):
        from fyp_ums import tuning

        lopsided = {
            "parameters": {"threshold_percentile": 94.0},
            "mean_iou": 0.40,
            "iou_by_patch_type": {"noise": 0.99, "naturalistic": 0.0, "face_like": 0.2},
            "worst_patch_type_iou": 0.0,
        }
        balanced = {
            "parameters": {"threshold_percentile": 90.0},
            "mean_iou": 0.35,
            "iou_by_patch_type": {"noise": 0.40, "naturalistic": 0.33, "face_like": 0.32},
            "worst_patch_type_iou": 0.32,
        }
        chosen = tuning.choose([lopsided, balanced])
        self.assertEqual(chosen["parameters"]["threshold_percentile"], 90.0,
                         "a configuration that is useless on one patch type "
                         "must not win on its mean")

    def test_a_near_zero_worst_case_is_decided_on_the_mean(self):
        """When neither configuration localises a patch type, 0.003 against
        0.007 is noise. Letting it decide would pick constants that are worse
        everywhere else, which is what happens to the entropy localiser on the
        smooth patch types."""
        from fyp_ums import tuning

        marginally_better_worst_case = {
            "parameters": {"disk_radius": 9},
            "mean_iou": 0.120,
            "iou_by_patch_type": {"noise": 0.342, "naturalistic": 0.007, "face_like": 0.010},
            "worst_patch_type_iou": 0.007,
        }
        far_better_overall = {
            "parameters": {"disk_radius": 3},
            "mean_iou": 0.288,
            "iou_by_patch_type": {"noise": 0.863, "naturalistic": 0.000, "face_like": 0.000},
            "worst_patch_type_iou": 0.000,
        }
        chosen = tuning.choose([marginally_better_worst_case, far_better_overall])
        self.assertEqual(chosen["parameters"]["disk_radius"], 3)

    def test_a_real_worst_case_difference_still_decides(self):
        from fyp_ums import tuning

        high_mean = {
            "parameters": {"name": "lopsided"},
            "mean_iou": 0.60,
            "iou_by_patch_type": {"noise": 0.95, "naturalistic": 0.10, "face_like": 0.75},
            "worst_patch_type_iou": 0.10,
        }
        balanced = {
            "parameters": {"name": "balanced"},
            "mean_iou": 0.55,
            "iou_by_patch_type": {"noise": 0.62, "naturalistic": 0.50, "face_like": 0.53},
            "worst_patch_type_iou": 0.50,
        }
        self.assertEqual(tuning.choose([high_mean, balanced])["parameters"]["name"],
                         "balanced")

    def test_the_sweep_finds_a_planted_high_frequency_patch(self):
        from fyp_ums import tuning

        rng = np.random.default_rng(7)
        image = np.full((200, 200, 3), 128, dtype=np.uint8)
        # A little smooth structure so the background is not perfectly flat.
        image[:, :, 0] = np.linspace(100, 160, 200).astype(np.uint8)
        truth = np.zeros((200, 200), dtype=np.uint8)
        image[80:120, 80:120] = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
        truth[80:120, 80:120] = 255

        import cv2 as _cv2
        sample = {
            "rgb": image,
            "gray": _cv2.cvtColor(image, _cv2.COLOR_RGB2GRAY),
            "truth": truth,
            "face_box": (0, 0, 200, 200),
            "patch_type": "noise",
        }
        results = tuning.sweep_entropy(
            [sample],
            grid={"quantisation_levels": (16,), "disk_radius": (5, 7),
                  "threshold_percentile": (90.0, 94.0)},
            log=lambda *a: None)
        self.assertEqual(len(results), 4)
        self.assertGreater(max(r["mean_iou"] for r in results), 0.5)

    def test_every_swept_configuration_reports_each_patch_type(self):
        from fyp_ums import tuning

        rng = np.random.default_rng(3)
        samples = []
        for patch_type in ("noise", "naturalistic"):
            image = np.full((120, 120, 3), 120, dtype=np.uint8)
            truth = np.zeros((120, 120), dtype=np.uint8)
            block = (rng.integers(0, 255, (30, 30, 3), dtype=np.uint8)
                     if patch_type == "noise"
                     else np.full((30, 30, 3), 200, dtype=np.uint8))
            image[45:75, 45:75] = block
            truth[45:75, 45:75] = 255
            import cv2 as _cv2
            samples.append({
                "rgb": image,
                "gray": _cv2.cvtColor(image, _cv2.COLOR_RGB2GRAY),
                "truth": truth,
                "face_box": (0, 0, 120, 120),
                "patch_type": patch_type,
            })

        results = tuning.sweep_pad(
            samples,
            grid={"fusion_weights": ((0.25, 0.25, 0.25, 0.25), (1.0, 0.0, 0.0, 0.0)),
                  "threshold_percentile": (94.0,)},
            log=lambda *a: None)
        for record in results:
            self.assertEqual(set(record["iou_by_patch_type"]),
                             {"noise", "naturalistic"})
            self.assertEqual(record["worst_patch_type_iou"],
                             min(record["iou_by_patch_type"].values()))


class TestOptimisedAttack(unittest.TestCase):
    """The decision logic of the optimised patch attack (Chapter 5)."""

    def test_goal_follows_the_pair_label(self):
        from fyp_ums import attack
        self.assertEqual(attack.goal(1), "dodging")
        self.assertEqual(attack.goal(0), "impersonation")

    def test_crossed_means_the_decision_is_wrong(self):
        from fyp_ums import attack
        self.assertTrue(attack.crossed(1.2, 1, 1.0))    # genuine rejected
        self.assertFalse(attack.crossed(0.8, 1, 1.0))   # genuine accepted
        self.assertTrue(attack.crossed(0.8, 0, 1.0))    # impostor accepted
        self.assertFalse(attack.crossed(1.2, 0, 1.0))   # impostor rejected

    def test_margin_loss_is_zero_only_beyond_the_margin(self):
        import torch
        from fyp_ums import attack
        t = lambda v: torch.tensor(v)
        self.assertGreater(attack.margin_loss(torch, t(1.05), 1, 1.0, 0.1).item(), 0)
        self.assertEqual(attack.margin_loss(torch, t(1.15), 1, 1.0, 0.1).item(), 0)
        self.assertGreater(attack.margin_loss(torch, t(0.95), 0, 1.0, 0.1).item(), 0)
        self.assertEqual(attack.margin_loss(torch, t(0.85), 0, 1.0, 0.1).item(), 0)

    def test_optimised_family_is_held_out_of_tuning(self):
        self.assertEqual(len(config.all_conditions()), 27)
        self.assertEqual(len(config.attack_conditions()), 9)
        tuned_types = {c[0] for c in config.all_conditions()}
        self.assertFalse(tuned_types & set(config.ATTACK_PATCH_TYPES))

    def test_a_stored_patch_is_not_reused_after_the_threshold_changes(self):
        from fyp_ums import pipeline
        self.assertNotEqual(pipeline._attack_signature(1.0),
                            pipeline._attack_signature(1.1))
