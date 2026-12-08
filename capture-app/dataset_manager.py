"""
Dataset manager for ML model training data collection.
Organizes images into train/test directories, tracks prefix index numbers,
and computes live Train:Test ratios with 80:20 target guidance.
"""

import os
import re
import json
import time
import shutil
import logging
from typing import Dict, Any, List, Optional, Tuple

logger = logging.getLogger("dataset_manager")


class DatasetManager:
    """
    Manages filesystem storage, image indexing, metadata logging,
    and Train:Test split ratio calculations.
    """

    def __init__(self, base_dir: str = "dataset"):
        self.base_dir = os.path.abspath(base_dir)
        self.train_dir = os.path.join(self.base_dir, "train")
        self.test_dir = os.path.join(self.base_dir, "test")
        self.metadata_file = os.path.join(self.base_dir, "metadata.jsonl")

        self.recent_captures: List[Dict[str, Any]] = []
        self.max_recent = 50

        self._ensure_directories()
        self._load_recent_captures()

    def _ensure_directories(self):
        """Create base dataset directories if they do not exist."""
        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)

    def _load_recent_captures(self):
        """Load recent captures from metadata.jsonl if available."""
        if not os.path.exists(self.metadata_file):
            return

        try:
            with open(self.metadata_file, "r", encoding="utf-8") as f:
                lines = f.readlines()
                for line in lines[-self.max_recent:]:
                    line = line.strip()
                    if line:
                        try:
                            record = json.loads(line)
                            if os.path.exists(record.get("full_path", "")):
                                self.recent_captures.append(record)
                        except json.JSONDecodeError:
                            continue
        except Exception as e:
            logger.warning(f"Could not load metadata: {e}")

    def sanitize_prefix(self, prefix: str) -> str:
        """Sanitize prefix string for safe folder and file naming."""
        clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", prefix.strip()).strip("_")
        return clean if clean else "sample"

    def get_target_dir(self, split: str, prefix: str, use_class_subfolder: bool = True) -> str:
        """
        Get the target directory for saving an image.
        split: 'train' or 'test'
        """
        split_clean = "test" if str(split).lower() == "test" else "train"
        base_split_dir = self.test_dir if split_clean == "test" else self.train_dir

        if use_class_subfolder:
            target = os.path.join(base_split_dir, self.sanitize_prefix(prefix))
        else:
            target = base_split_dir

        os.makedirs(target, exist_ok=True)
        return target

    def get_next_index(self, prefix: str, split: Optional[str] = None) -> int:
        """
        Scan existing files matching the prefix and return the highest index + 1.
        If split is None, scans both train and test to ensure globally unique indices.
        """
        clean_prefix = self.sanitize_prefix(prefix)
        dirs_to_scan = []

        if split:
            split_clean = "test" if str(split).lower() == "test" else "train"
            split_dir = self.test_dir if split_clean == "test" else self.train_dir
            dirs_to_scan.append(os.path.join(split_dir, clean_prefix))
            dirs_to_scan.append(split_dir)
        else:
            for s_dir in [self.train_dir, self.test_dir]:
                dirs_to_scan.append(os.path.join(s_dir, clean_prefix))
                dirs_to_scan.append(s_dir)

        pattern = re.compile(rf"^{re.escape(clean_prefix)}[_\-](\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)
        max_idx = 0

        for d in dirs_to_scan:
            if os.path.exists(d):
                try:
                    for fname in os.listdir(d):
                        m = pattern.match(fname)
                        if m:
                            idx = int(m.group(1))
                            if idx > max_idx:
                                max_idx = idx
                except Exception as e:
                    logger.debug(f"Error reading directory {d}: {e}")

        return max_idx + 1

    def format_filename(self, prefix: str, index: int, padding: int = 4, extension: str = "jpg") -> str:
        """Generate filename format: {prefix}_{index:04d}.jpg."""
        clean_prefix = self.sanitize_prefix(prefix)
        ext = extension.lstrip(".").lower()
        if padding > 0:
            index_str = str(index).zfill(padding)
        else:
            index_str = str(index)
        return f"{clean_prefix}_{index_str}.{ext}"

    def get_stats(self, active_prefix: Optional[str] = None) -> Dict[str, Any]:
        """
        Calculate counts and Train:Test ratio (target 80:20).
        Computes both class-specific stats (if active_prefix given) and overall stats.
        """
        def count_images_in_tree(root_dir: str, prefix_filter: Optional[str] = None) -> int:
            count = 0
            if not os.path.exists(root_dir):
                return 0
            clean_pf = self.sanitize_prefix(prefix_filter) if prefix_filter else None
            pattern = re.compile(rf"^{re.escape(clean_pf)}[_\-].*\.(jpg|jpeg|png)$", re.IGNORECASE) if clean_pf else None

            for dirpath, _, filenames in os.walk(root_dir):
                for f in filenames:
                    if f.lower().endswith((".jpg", ".jpeg", ".png")):
                        if pattern is not None:
                            if pattern.match(f):
                                count += 1
                        else:
                            count += 1
            return count

        # Overall stats
        overall_train = count_images_in_tree(self.train_dir)
        overall_test = count_images_in_tree(self.test_dir)
        overall_total = overall_train + overall_test
        overall_train_ratio = round((overall_train / overall_total) * 100, 1) if overall_total > 0 else 0.0
        overall_test_ratio = round((overall_test / overall_total) * 100, 1) if overall_total > 0 else 0.0

        # Prefix specific stats
        clean_prefix = self.sanitize_prefix(active_prefix) if active_prefix else None
        if clean_prefix:
            prefix_train = count_images_in_tree(self.train_dir, clean_prefix)
            prefix_test = count_images_in_tree(self.test_dir, clean_prefix)
            prefix_total = prefix_train + prefix_test
            prefix_train_ratio = round((prefix_train / prefix_total) * 100, 1) if prefix_total > 0 else 0.0
            prefix_test_ratio = round((prefix_test / prefix_total) * 100, 1) if prefix_total > 0 else 0.0
        else:
            prefix_train = overall_train
            prefix_test = overall_test
            prefix_total = overall_total
            prefix_train_ratio = overall_train_ratio
            prefix_test_ratio = overall_test_ratio

        # Determine ratio status message and smart recommendation
        # Target: 80% Train, 20% Test (ratio 4:1)
        recommended_split = "train"
        if prefix_total == 0:
            status_text = "Empty dataset: Start by capturing Train images"
            status_color = "neutral"
            recommended_split = "train"
        else:
            # Check how close to 80:20
            diff = prefix_train_ratio - 80.0
            if abs(diff) <= 5.0:
                status_text = f"Balanced! Train {prefix_train_ratio:.0f}% / Test {prefix_test_ratio:.0f}% (Target 80:20)"
                status_color = "optimal"
                # If balanced, alternate according to 4:1 (if total % 5 == 4, test, else train)
                recommended_split = "test" if (prefix_total % 5 == 4) else "train"
            elif prefix_train_ratio > 85.0:
                status_text = f"Train heavy ({prefix_train_ratio:.0f}%). Add more Test images!"
                status_color = "warning"
                recommended_split = "test"
            else:
                status_text = f"Test heavy ({prefix_test_ratio:.0f}%). Add more Train images!"
                status_color = "info"
                recommended_split = "train"

        return {
            "active_prefix": clean_prefix or "all",
            "prefix_stats": {
                "train_count": prefix_train,
                "test_count": prefix_test,
                "total_count": prefix_total,
                "train_pct": prefix_train_ratio,
                "test_pct": prefix_test_ratio,
            },
            "overall_stats": {
                "train_count": overall_train,
                "test_count": overall_test,
                "total_count": overall_total,
                "train_pct": overall_train_ratio,
                "test_pct": overall_test_ratio,
            },
            "target": {"train_pct": 80, "test_pct": 20},
            "ratio_status": {
                "text": status_text,
                "color": status_color,
                "recommended_split": recommended_split,
            },
        }

    def save_image(
        self,
        image_bytes: bytes,
        prefix: str,
        index: int,
        split: str,
        crop_box: Optional[Dict[str, Any]] = None,
        padding: int = 4,
        extension: str = "jpg",
        use_class_subfolder: bool = True
    ) -> Dict[str, Any]:
        """Save captured image and record metadata."""
        split_clean = "test" if str(split).lower() == "test" else "train"
        target_dir = self.get_target_dir(split_clean, prefix, use_class_subfolder)
        filename = self.format_filename(prefix, index, padding, extension)
        full_path = os.path.join(target_dir, filename)

        # Write image bytes
        with open(full_path, "wb") as f:
            f.write(image_bytes)

        rel_path = os.path.relpath(full_path, self.base_dir)
        web_url = f"/dataset_files/{rel_path.replace(os.sep, '/')}"

        record = {
            "id": f"{int(time.time() * 1000)}",
            "filename": filename,
            "prefix": self.sanitize_prefix(prefix),
            "index": index,
            "split": split_clean,
            "rel_path": rel_path,
            "full_path": full_path,
            "web_url": web_url,
            "crop_box": crop_box or {},
            "file_size": len(image_bytes),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        # Append to metadata log
        try:
            with open(self.metadata_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as e:
            logger.error(f"Failed to append metadata: {e}")

        # Update in-memory recent captures
        self.recent_captures.insert(0, record)
        if len(self.recent_captures) > self.max_recent:
            self.recent_captures.pop()

        return record

    def delete_capture(self, file_path_or_url: str) -> bool:
        """Delete an image file from disk and remove from recent captures."""
        # Normalize path
        target_path = None
        for rec in list(self.recent_captures):
            if rec.get("web_url") == file_path_or_url or rec.get("rel_path") == file_path_or_url or rec.get("full_path") == file_path_or_url:
                target_path = rec.get("full_path")
                self.recent_captures.remove(rec)
                break

        if not target_path:
            # Fallback path lookup in base_dir
            clean = file_path_or_url.replace("/dataset_files/", "").lstrip("/\\")
            candidate = os.path.join(self.base_dir, clean)
            if os.path.exists(candidate):
                target_path = candidate

        if target_path and os.path.exists(target_path):
            try:
                os.remove(target_path)
                logger.info(f"Deleted image: {target_path}")
                return True
            except Exception as e:
                logger.error(f"Error deleting file {target_path}: {e}")
                return False

        return False

    def list_classes(self) -> List[str]:
        """List all distinct classes/prefixes found in the dataset."""
        classes = set()
        for root in [self.train_dir, self.test_dir]:
            if os.path.exists(root):
                for item in os.listdir(root):
                    p = os.path.join(root, item)
                    if os.path.isdir(p):
                        classes.add(item)
                    else:
                        m = re.match(r"^([a-zA-Z0-9_\-]+)[_\-]\d+\.", item)
                        if m:
                            classes.add(m.group(1))
        return sorted(list(classes))

    def create_zip_archive(self, output_path: Optional[str] = None) -> str:
        """Create a zip archive of the entire dataset directory for export."""
        if output_path is None:
            output_path = os.path.join(self.base_dir, "dataset_export")

        archive_format = "zip"
        zip_file = shutil.make_archive(output_path, archive_format, self.base_dir)
        return zip_file
