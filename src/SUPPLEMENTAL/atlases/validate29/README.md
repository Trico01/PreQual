# VALiDATe29 squirrel monkey atlas (default atlas of prequal-a)

Built from the VALiDATe29 release (CC BY 4.0, see `LICENSE.txt`). All files are on the release grid:
212 x 212 x 212, 0.3 mm isotropic, RAS, origin near the brain centre.

| File | Content | Made from |
|---|---|---|
| `template_fa.nii.gz` | FA template | `VALiDATe7-invivo-fa.nii.gz`: NaN set to 0, masked, clipped to [0, 1] |
| `template_b0.nii.gz` | b0 template (for `--atlas_reg_type b0`) | `VALiDATe22-t2.nii.gz`: NaN set to 0, masked |
| `template_mask.nii.gz` | Brain mask, used by the axis check | `VALiDATe-brainmask.nii.gz` |
| `labels.nii.gz` | White matter labels only (values 19-80, 57 labels) | `VALiDATe3-labels.nii.gz` with the grey matter and ventricle labels set to 0 |
| `labels.txt` | `<label value> <name>` | `VALiDATe-labels.txt`, white matter part. Label 54 is named `..._branch_II` in the release; renamed `..._branch_I` to match its abbreviation (ILFI) and label 53 |

Label values are the release's own, so they are not contiguous (22, 29, 42, 65 and 66 are unused).

`atlas.json`:

- `description`: printed in the PDF methods.
- `center_labels`: label values whose centroid centres the tensor glyph page: 20 and 21, the genu and
  splenium of the corpus callosum, as in the human atlas.
- `citations`: references printed in the PDF methods.

Choices you may want to change:

- For ex vivo data, the release's `VALiDATe5-exvivo-fa.nii.gz` is likely a closer FA template.
  Process it the same way and save it as `template_fa.nii.gz`.
- To analyse the grey matter or ventricle labels too, take them from `VALiDATe3-labels.nii.gz` and add
  them to `labels.txt`.

Any other species: copy this folder to `atlases/<name>/`, fill it the same way and run with `--atlas <name>`.
