import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import concurrent.futures
from tqdm import tqdm
import os
from ultralytics import YOLO
import pydicom


class MammogramZoneLabeler:
    def __init__(
        self,
        retro_width_ratio=0.15,
        retro_height_ratio=0.25,
        nml_width_ratio=0.30,
        nml_height_ratio=0.4,
        medial_width_ratio=0.3,
        medial_height_ratio=0.8,
    ):
        self.retro_width_ratio = retro_width_ratio
        self.retro_height_ratio = retro_height_ratio
        self.nml_height_ratio = nml_height_ratio
        self.nml_width_ratio = nml_width_ratio
        self.medial_width_ratio = medial_width_ratio
        self.medial_height_ratio = medial_height_ratio
        self.mlo_model = model = YOLO(
            r"/home/deniztemur/VinDrMammo/src/ForbiddenZones/best_mlo_pectoral_muscle.pt",
            task="pose",
        )
        self.dicom_path = r"/home/deniztemur/Dataset/vindr_dicom_zip/vindr-mammo-a-large-scale-benchmark-dataset-for-computer-aided-detection-and-diagnosis-in-full-field-digital-mammography-1.0.0/images"

    def process_row(
        self,
        row,
        base_path="/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped",
    ):

        study_id, img_id = row["study_id"], row["image_id"]
        view = row["view_position"].upper()
        img = cv2.imread(os.path.join(base_path, study_id, f"{img_id}.png"))

        if "CC" in view:
            return self.process_cc(row, img)
        return self.process_mlo(row, img)

    def _get_pixel_spacing(self, study_id, img_id):
        """Extracts mm/pixel spacing from DICOM metadata."""
        try:
            # VinDr-Mammo uses .dicom extension in the original structure
            path = os.path.join(self.dicom_path, study_id, f"{img_id}.dicom")
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            # (0028, 0030) Pixel Spacing or (0018, 1164) Imager Pixel Spacing
            spacing = getattr(
                ds, "PixelSpacing", getattr(ds, "ImagerPixelSpacing", [0.07, 0.07])
            )
            return float(spacing[0])
        except Exception:
            return 0.07  # Default fallback

    def _check_overlap(self, bbox, zone_poly, img_shape):
        """
        Robust overlap check using pixel masks.
        Works for non-convex, clipped, or irregular polygons.
        """
        x1, y1, x2, y2 = map(int, bbox)
        bbox_area = (x2 - x1) * (y2 - y1)
        if bbox_area <= 0:
            return False

        # 1. Create a mask for the bounding box
        mask_bbox = np.zeros(img_shape[:2], dtype=np.uint8)
        cv2.rectangle(mask_bbox, (x1, y1), (x2, y2), 255, -1)

        # 2. Create a mask for the forbidden zone polygon
        mask_zone = np.zeros(img_shape[:2], dtype=np.uint8)
        # Ensure zone_poly is the right shape for fillPoly (N, 1, 2)
        cv2.fillPoly(mask_zone, [zone_poly.astype(np.int32)], 255)

        # 3. Calculate intersection area (logical AND)
        intersection = cv2.bitwise_and(mask_bbox, mask_zone)
        overlap_px = np.count_nonzero(intersection)

        # 4. Return True if overlap is > 5% of the finding's area
        return (overlap_px / bbox_area) >= 0.05

    def _process_single_index(self, index, df, base_path):
        """Helper method to process a single row safely inside a thread."""
        # Slice the 1-row dataframe here to keep memory overhead low
        row_df = df.iloc[index]

        result = self.process_row(row_df, base_path)
        forbidden_list = result.get("forbidden", [])

        if not forbidden_list:
            return index, "NFZ"  # No Forbidden Zone
        return index, ", ".join(forbidden_list)

    def single_apply_to_dataframe(
        self,
        df,
        base_path="/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped",
        max_workers=None,  # Kept for signature compatibility
    ):
        """
        Sequential version to prevent memory/GPU crashes.
        """
        # Pre-allocate a list to hold results
        results = [""] * len(df)

        print(f"Processing {len(df)} images sequentially...")

        # Standard loop using tqdm for the progress bar
        for i in tqdm(range(len(df)), desc="Analyzing Mammograms"):
            # Direct call to the existing helper
            finding = df.iloc[i]["finding_categories"]
            if finding == "No Finding":
                continue
            idx, zone_label = self._process_single_index(i, df, base_path)
            results[idx] = zone_label

        # Assign to a copy of the dataframe
        result_df = df.copy()
        result_df["forbidden_zone"] = results

        return result_df

    def fast_apply_to_dataframe(
        self,
        df,
        base_path="/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped",
        max_workers=None,
    ):
        """
        Parallelized version for massive datasets.
        """
        # Automatically determine a good number of threads if not provided
        if max_workers is None:
            max_workers = min(32, (os.cpu_count() or 1) * 2)

        # Pre-allocate a list to hold results in the exact original order
        results = [""] * len(df)

        print(f"Firing up {max_workers} threads to process {len(df)} images...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all indices to the thread pool
            futures = [
                executor.submit(self._process_single_index, i, df, base_path)
                for i in range(len(df))
            ]

            # as_completed yields results as soon as they finish, tqdm gives us the progress bar
            for future in tqdm(
                concurrent.futures.as_completed(futures),
                total=len(df),
                desc="Analyzing Mammograms",
            ):
                idx, zone_label = future.result()
                results[idx] = zone_label

        # Assign to a copy of the dataframe to keep things clean
        result_df = df.copy()
        result_df["forbidden_zone"] = results

        return result_df

    def _get_breast_base(self, img, target_height):
        """
        Auto-detects breast direction and slides inward from the tip
        until the breast is thick enough to support the retroareolar box.
        """
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        _, raw_mask = cv2.threshold(img_gray, 5, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(
            raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return (0, 0), (0, 0), (0, img.shape[1]), (0, img.shape[0]), 0, True

        c = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(raw_mask)
        cv2.drawContours(mask, [c], -1, 255, thickness=cv2.FILLED)

        y_coords, x_coords = np.where(mask > 0)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        w = img.shape[1]

        # 1. AUTO-DIRECTION: Which side is the chest wall? (Ignore CSV laterality)
        # Compare tissue mass on the left 10% vs right 10% of the image
        span_at_left = np.sum(mask[:, x_min : x_min + int(w * 0.1)] > 0)
        span_at_right = np.sum(mask[:, x_max - int(w * 0.1) : x_max] > 0)
        points_right = (
            span_at_left > span_at_right
        )  # True = Chest wall on left, Nipple on right
        chest_wall_x = x_min if points_right else x_max

        # 2. Map vertical spans
        col_sums = np.sum(mask > 0, axis=0)
        valid_x = np.where(col_sums > 0)[0]
        col_spans = []
        for col_idx in valid_x:
            y_pts = np.where(mask[:, col_idx] > 0)[0]
            if len(y_pts) > 0:
                col_spans.append((col_idx, y_pts[-1] - y_pts[0], y_pts[0], y_pts[-1]))

        # 3. Slide inward from the tip to find the Areolar Base
        ordered_cols = sorted(col_spans, key=lambda x: x[0], reverse=points_right)

        base_idx = 0
        for i, (x, span, y_start, y_end) in enumerate(ordered_cols):
            # Box only anchors when breast thickness is at least 50% of the box height
            if span >= target_height * 0.5:
                base_idx = i
                break

        base_x = ordered_cols[base_idx][0]
        base_y = int((ordered_cols[base_idx][2] + ordered_cols[base_idx][3]) / 2)

        # Keep track of the extreme tip just for the visual marker
        tip_x = ordered_cols[0][0]
        tip_y = int((ordered_cols[0][2] + ordered_cols[0][3]) / 2)

        return (
            (base_x, base_y),
            (tip_x, tip_y),
            (x_min, x_max),
            (y_min, y_max),
            chest_wall_x,
            points_right,
        )

    def process_cc(self, row, img):
        h, w = img.shape[:2]
        px_spacing = self._get_pixel_spacing(row["study_id"], row["image_id"])

        # 1. Define standard clinical heights in px
        rh_px = 45.0 / px_spacing  # 4.5 cm vertical span for Retroareolar
        nml_h_px = 100.0 / px_spacing  # 10.0 cm vertical span for posterior zones

        # 2. Extract breast geometry using the standard height
        base_pt, tip_pt, (x_min, x_max), _, chest_wall_x, points_right = (
            self._get_breast_base(img, rh_px)
        )

        # 3. Calculate Breast Depth & Apply the 40% Collision Cap
        # Ensures Retroareolar (2cm) and NML (3cm) never touch in small crops
        breast_depth_px = abs(base_pt[0] - chest_wall_x)
        rw = min(20.0 / px_spacing, breast_depth_px * 0.40)
        nml_w = min(30.0 / px_spacing, breast_depth_px * 0.40)

        # 4. Retroareolar (Sub-areolar pocket)
        rx = base_pt[0] - rw if points_right else base_pt[0]
        ry = base_pt[1] - (rh_px / 2)
        retro_rect = [rx, ry, rw, rh_px]

        # 5. No Man's Land (Posterior-Lateral)
        nml_x = x_min if points_right else x_max - nml_w
        nml_y = base_pt[1] - (nml_h_px / 2)
        nml_rect = [nml_x, nml_y, nml_w, nml_h_px]

        # 6. Medial Half (Posterior-Medial, below NML)
        med_w = 35.0 / px_spacing  # Standard 3.5 cm medial depth
        med_x = x_min if points_right else x_max - med_w
        med_y_start = nml_y + nml_h_px
        med_h = h - med_y_start
        med_rect = [med_x, med_y_start, med_w, med_h]

        bbox = [row["crp_xmin"], row["crp_ymin"], row["crp_xmax"], row["crp_ymax"]]

        def rect_to_poly(r):
            return np.array(
                [
                    [r[0], r[1]],
                    [r[0] + r[2], r[1]],
                    [r[0] + r[2], r[1] + r[3]],
                    [r[0], r[1] + r[3]],
                ],
                dtype=np.float32,
            )

        forbidden = []
        img_h_w = img.shape[:2]
        if self._check_overlap(bbox, rect_to_poly(retro_rect), img_h_w):
            forbidden.append("Retroareolar")
        if self._check_overlap(bbox, rect_to_poly(nml_rect), img_h_w):
            forbidden.append("No Man's Land")
        if self._check_overlap(bbox, rect_to_poly(med_rect), img_h_w):
            forbidden.append("Medial Half")

        return {
            "img": img,
            "forbidden": list(set(forbidden)),
            "nipple": tip_pt,
            "base": base_pt,
            "finding": row["finding_categories"],
            "bbox": [
                row["crp_xmin"],
                row["crp_ymin"],
                row["crp_xmax"],
                row["crp_ymax"],
            ],
            "zones": {
                "retro_cc": retro_rect,
                "nml_cc": nml_rect,
                "medial_cc": med_rect,
            },
        }

    def map_kpts_to_orig(self, kpts_640, orig_shape, laterality, target_size=640):
        """
        Reverts keypoints from a padded/resized 640x640 image back to original dimensions.
        """
        orig_h, orig_w = orig_shape[:2]

        # 1. Replicate your scaling logic
        scale = target_size / max(orig_h, orig_w)
        nw, nh = int(orig_w * scale), int(orig_h * scale)

        # 2. Replicate your padding logic (The 'Offsets')
        pw = target_size - nw
        ph = target_size - nh

        pt = ph // 2  # Top padding
        # Your specific laterality shift:
        pl = 0 if laterality == "L" else (pw if laterality == "R" else pw // 2)

        # 3. Apply the Inverse Transformation
        # Subtract the padding first, then divide by scale
        kpts_orig = np.copy(kpts_640).astype(float)
        kpts_orig[:, 0] = (kpts_640[:, 0] - pl) / scale  # X coordinate
        kpts_orig[:, 1] = (kpts_640[:, 1] - pt) / scale  # Y coordinate

        return kpts_orig

    def process_mlo(self, row, img):
        img_shape = img.shape
        TARGET_SIZE = 640
        scale = TARGET_SIZE / max(img.shape[:2])
        nw, nh = int(img.shape[1] * scale), int(img.shape[0] * scale)
        processed_img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pw = TARGET_SIZE - nw
        ph = TARGET_SIZE - nh
        pt = ph // 2
        pb = ph - pt
        lat = row.laterality if hasattr(row.laterality, "values") else row.laterality
        pl = 0 if lat == "L" else (pw if lat == "R" else pw // 2)
        pr = TARGET_SIZE - nw - pl

        processed_img = cv2.copyMakeBorder(
            processed_img, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0
        )
        results = self.mlo_model(processed_img, verbose=False)[0]
        kpts_640 = results.keypoints.xy[0].cpu().numpy()
        kpts_orig = self.map_kpts_to_orig(
            kpts_640=kpts_640,
            orig_shape=img_shape,
            laterality=row.laterality,
            target_size=640,
        )

        # ---------------------------------------------------------
        # 3. GEOMETRIC POLYGON GENERATION
        # ---------------------------------------------------------
        # Assuming kpts_orig returns exactly [Nipple, Pectoral_Upper, Pectoral_Lower]
        N = np.array(kpts_orig[0], dtype=float)
        P_up = np.array(kpts_orig[1], dtype=float)
        P_low = np.array(kpts_orig[2], dtype=float)

        # Define zone sizes (you can pull these from `self` just like in process_cc)

        ra_width_px = getattr(self, "mlo_retro_width", 150)
        ra_height_px = getattr(self, "mlo_retro_height", 450)

        # Determine inward orientation
        muscle_vec = P_low - P_up
        muscle_norm = np.linalg.norm(muscle_vec)

        # Prevent division by zero if keypoints fail and overlap
        muscle_unit_vec = (
            muscle_vec / muscle_norm if muscle_norm > 0 else np.array([0, 1])
        )

        normal_base = np.array([-muscle_unit_vec[1], muscle_unit_vec[0]])
        muscle_midpoint = (P_up + P_low) / 2.0
        vec_to_nipple = N - muscle_midpoint
        dist_to_muscle = np.linalg.norm(vec_to_nipple)
        nipple_axis_unit = (
            vec_to_nipple / dist_to_muscle if dist_to_muscle > 0 else np.array([1, 0])
        )
        ra_height_unit = np.array([-nipple_axis_unit[1], nipple_axis_unit[0]])
        # Inward correction: Milky Way points toward nipple, Retro points toward muscle
        if np.dot(normal_base, vec_to_nipple) < 0:
            mw_normal = -normal_base
        else:
            mw_normal = normal_base

        px_spacing = self._get_pixel_spacing(row["study_id"], row["image_id"])

        # A. Calculate the Nipple-to-Muscle Axis
        muscle_midpoint = (P_up + P_low) / 2.0
        vec_to_nipple = N - muscle_midpoint
        dist_to_muscle = np.linalg.norm(vec_to_nipple)
        nipple_axis_unit = (
            vec_to_nipple / dist_to_muscle if dist_to_muscle > 0 else -mw_normal
        )
        mw_width_px = min(35.0 / px_spacing, dist_to_muscle * 0.20)
        # B. Blend the axes (alpha=0.4: 60% muscle-parallel, 40% nipple-aligned)
        alpha = 1.4
        blended_axis = ((1 - alpha) * (-mw_normal)) + (alpha * nipple_axis_unit)
        blended_axis /= np.linalg.norm(blended_axis)

        # C. Set physical sizes with anatomical caps
        ra_width_px = min(20.0 / px_spacing, dist_to_muscle * 0.30)
        ra_height_px = 45.0 / px_spacing
        # mw_width_px = min(35.0 / px_spacing, dist_to_muscle * 0.40)

        # D. Build Retroareolar Polygon (using the dampened height axis)
        ra_height_unit = np.array([-blended_axis[1], blended_axis[0]])
        ra_anchor_top = N - (ra_height_unit * (ra_height_px / 2.0))
        ra_anchor_bottom = N + (ra_height_unit * (ra_height_px / 2.0))
        ra_p3 = ra_anchor_bottom - (blended_axis * ra_width_px)
        ra_p4 = ra_anchor_top - (blended_axis * ra_width_px)
        retro_poly_raw = np.array(
            [ra_anchor_top, ra_anchor_bottom, ra_p3, ra_p4], dtype=np.float32
        )

        # E. Build Milky Way Polygon (anchored at muscle, extending inward)
        mw_p1, mw_p2 = P_up, P_low
        mw_p3 = P_low + (mw_normal * mw_width_px)
        mw_p4 = P_up + (mw_normal * mw_width_px)
        milky_poly_raw = np.array([mw_p1, mw_p2, mw_p3, mw_p4], dtype=np.float32)

        # F. Realistic Clipping and Pixel-Mask Overlap Check
        img_h_w = img.shape[:2]
        _, mask = cv2.threshold(
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5, 255, cv2.THRESH_BINARY
        )

        def clip_and_check(poly_raw, bbox, breast_mask):
            m = np.zeros_like(breast_mask)
            cv2.fillPoly(m, [poly_raw.astype(np.int32)], 255)
            clipped_mask = cv2.bitwise_and(m, breast_mask)

            # Generate final polygon for visualization
            cnts, _ = cv2.findContours(
                clipped_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            final_poly = cnts[0].reshape(-1, 2) if cnts else poly_raw

            # 5% area overlap check using the pixel masks
            is_inside = self._check_overlap(bbox, final_poly, img_h_w)
            return final_poly, is_inside

        bbox = [row["crp_xmin"], row["crp_ymin"], row["crp_xmax"], row["crp_ymax"]]
        retro_poly, in_retro = clip_and_check(retro_poly_raw, bbox, mask)
        milky_poly, in_milky = clip_and_check(milky_poly_raw, bbox, mask)

        forbidden = []
        if in_retro:
            forbidden.append("Retroareolar")
        if in_milky:
            forbidden.append("Milky Way")
        return {
            "img": img,
            "forbidden": list(set(forbidden)),
            "nipple": tuple(N.astype(int)),
            "base": tuple(
                N.astype(int)
            ),  # Kept base matching your nipple coord for consistency
            "mw_anchor": (tuple(P_up.astype(int)), tuple(P_low.astype(int))),
            "finding": row["finding_categories"],
            "bbox": [
                row["crp_xmin"],
                row["crp_ymin"],
                row["crp_xmax"],
                row["crp_ymax"],
            ],
            "zones": {
                "retro_mlo": retro_poly.astype(
                    int
                ).tolist(),  # Casting to list of ints for easier JSON/Dictionary serialization later
                "milky_mlo": milky_poly.astype(int).tolist(),
            },
        }

    def visualize(self, res):
        img_rgb = cv2.cvtColor(res["img"], cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(1, figsize=(8, 12))
        ax.imshow(img_rgb)
        z = res["zones"]

        def draw_rect(key, color, alpha, lbl):
            if key in z:
                r = z[key]
                ax.add_patch(
                    patches.Rectangle(
                        (r[0], r[1]), r[2], r[3], color=color, alpha=alpha, label=lbl
                    )
                )

        def draw_poly(key, color, alpha, lbl):
            if key in z:
                ax.add_patch(
                    patches.Polygon(
                        z[key], closed=True, color=color, alpha=alpha, label=lbl
                    )
                )

        # CC uses rectangles, MLO uses dynamic polygons
        draw_rect("retro_cc", "blue", 0.3, "Retroareolar (CC)")
        draw_rect("nml_cc", "orange", 0.3, "No Man's Land (CC)")
        draw_rect("medial_cc", "green", 0.1, "Medial Half (CC)")

        draw_poly("retro_mlo", "blue", 0.3, "Retroareolar (MLO)")
        draw_poly("milky_mlo", "orange", 0.5, "Milky Way (MLO)")

        if "bbox" in res:
            x1, y1, x2, y2 = res["bbox"]
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2,
                    edgecolor="red",
                    facecolor="none",
                )
            )

        # Draw Anchors
        if "base" in res:
            ax.scatter(
                *res["base"],
                color="lime",
                s=100,
                marker="x",
                label="Retroareolar Anchor",
            )
        if "mw_anchor" in res:
            ax.scatter(
                *res["mw_anchor"],
                color="magenta",
                s=100,
                marker="o",
                label="Milky Way Anchor",
            )

        plt.title(
            f"Status: {', '.join(res['forbidden']) if res['forbidden'] else 'NFZ'}"
        )
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        by_label["finding"] = res["finding"]
        plt.legend(by_label.values(), by_label.keys(), loc="lower left")
        plt.show()

    def visualize_v2(self, res,save_path=None):
        img_rgb = cv2.cvtColor(res["img"], cv2.COLOR_BGR2RGB)
        fig, ax = plt.subplots(1, figsize=(8, 12))
        ax.imshow(img_rgb)
        z = res["zones"]

        def draw_rect(key, color, alpha, lbl):
            if key in z:
                r = z[key]
                ax.add_patch(
                    patches.Rectangle(
                        (r[0], r[1]), r[2], r[3], color=color, alpha=alpha, label=lbl
                    )
                )

        def draw_poly(key, color, alpha, lbl):
            if key in z:
                ax.add_patch(
                    patches.Polygon(
                        z[key], closed=True, color=color, alpha=alpha, label=lbl
                    )
                )

        # 1. Draw Zones
        draw_rect("retro_cc", "blue", 0.3, "Retroareolar (CC)")
        draw_rect("nml_cc", "orange", 0.3, "No Man's Land (CC)")
        draw_rect("medial_cc", "green", 0.1, "Medial Half (CC)")

        draw_poly("retro_mlo", "blue", 0.3, "Retroareolar (MLO)")
        draw_poly("milky_mlo", "orange", 0.5, "Milky Way (MLO)")

        # 2. Draw Bounding Box
        if "bbox" in res:
            x1, y1, x2, y2 = res["bbox"]
            ax.add_patch(
                patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=2,
                    edgecolor="red",
                    facecolor="none",
                )
            )
        """
        # 3. Draw Anchors
        if "base" in res:
            ax.scatter(
                *res["base"],
                color="lime",
                s=100,
                marker="x",
                label="Retroareolar Anchor",
            )
        if "mw_anchor" in res:
            ax.scatter(
                *res["mw_anchor"],
                color="magenta",
                s=100,
                marker="o",
                label="Milky Way Anchor",
            )
        """
        # 4. Handle Legends and Metadata
        plt.title(
            f"Status: {', '.join(res['forbidden']) if res['forbidden'] else 'NFZ'}"
        )

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))

        # Add the finding as a text-only entry in the legend
        finding_label = f"Finding: {res.get('finding', 'N/A')}"
        # Using a proxy artist (empty patch) to display the finding string
        by_label[finding_label] = patches.Patch(color="none", label=finding_label)

        # Change loc to 'lower left'
        ax.legend(
            by_label.values(),
            by_label.keys(),
            loc="lower left",
            fontsize="small",
            framealpha=0.8,
        )

        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        
        plt.show()
        plt.close(fig)
