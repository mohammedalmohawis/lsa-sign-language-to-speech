# Sample videos

Three real clips from the LSA64 **test split** (signers 9 and 10 —
completely excluded from training and validation), chosen to show the
range of real behavior, not just the best case.

| File | Ground truth | Model prediction | Result |
|---|---|---|---|
| `correct_020_010_001_SweetMilk.mp4` | Sweet milk (sign_id 20, signer 10) | "Sweet milk", confidence 0.9673 | Correct |
| `misclassified_001_009_001_Opaque_predicted_Bitter.mp4` | Opaque (sign_id 1, signer 9) | "Bitter", confidence 0.8399 | Wrong — real classification error, not hidden |
| `no_detection_010_009_002_Enemy.mp4` | Enemy (sign_id 10, signer 9) | No sign above the confidence threshold | The motion-based boundary detector didn't close a clean window on this clip |

Try any of them against the running backend:

```bash
curl -s -X POST http://localhost:8000/api/upload_video \
  -F "file=@samples/correct_020_010_001_SweetMilk.mp4" | python3 -m json.tool
```

`verification/sample_inference.json` is the saved output of the first
(correct) example, produced before packaging — included so you don't have
to take our word for the result.

These are three individual clips out of the full 3200-video LSA64 dataset,
included only as a lightweight, license-compatible sanity check. See
`docs/dataset_card.md` for how to download the complete dataset.
