"""SGGT scene update module.

Independent module — does NOT modify any existing file. Reads:
- Initial scene artifacts produced by
  ``run_instance_clip_mapping_v7_8_only_spatialoverlap_dbscan_merge_kf_semseg_export_for_crop.py``
  (nodes.json, clip_features.npy, object_repr_meta.json, RGB_D_for_next/...)
- New sequence under ``<floorplan_dir>/next_results/`` + ``<floorplan_dir>/next_traj.txt``

Outputs disappeared / appeared object lists + GLB visualizations.
The updated scene composition (unified next-round before-scene) is NOT in this
first version — disappeared / appeared are produced as separate artifacts.

Base threshold values are inherited (by reference, not mutation) from the SGGT
v7_8 spatialoverlap-dbscan-merge-kf config. Scene-update-only knobs live inside
``SUConfig``.
"""
