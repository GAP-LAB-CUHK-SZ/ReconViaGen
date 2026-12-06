import numpy as np
import cv2
import random
import torch
from typing import Tuple, Optional, Union
import math
from PIL import Image, ImageDraw


class MaskGenerator:
    def __init__(
        self,
        mask_prob: float = 0.5,
        min_mask_size: float = 0.1,
        max_mask_size: float = 0.3,
        shapes: list = None,
        max_masks_per_image: int = 10,
        ellipse_ratio: float = 0.4,
        geometric_ratio: float = 0.2,
        brush_stroke_ratio: float = 0.1,
        irregular_ratio: float = 0.2,
        half_object_prob: float = 0.5,
        random_shapes_prob: float = 0.5,
        depth_based_prob: float = 0.5,
        bbox_threshold: int = 10,
        depth_percentile_range: Tuple[float, float] = (0.0, 99.0),
    ):
        self.mask_prob = mask_prob
        self.min_mask_size = min_mask_size
        self.max_mask_size = max_mask_size
        self.max_masks_per_image = max_masks_per_image
        self.ellipse_ratio = ellipse_ratio
        self.geometric_ratio = geometric_ratio
        self.brush_stroke_ratio = brush_stroke_ratio
        self.irregular_ratio = irregular_ratio
        self.half_object_prob = half_object_prob
        self.random_shapes_prob = random_shapes_prob
        self.depth_based_prob = depth_based_prob
        self.bbox_threshold = bbox_threshold
        self.depth_percentile_range = depth_percentile_range
        self.shapes = shapes or ['ellipse', 'triangle', 'quadrilateral', 'polygon']
        self.last_occlusion_info = {
            'half_ratio': None, 'half_side': None,
            'random_shapes_count': None, 'depth_threshold': None, 'depth_percentile': None
        }

    def should_apply_mask(self) -> bool:
        return random.random() < self.mask_prob

    def detect_foreground_bbox(self, image: np.ndarray) -> Tuple[int, int, int, int]:
        if len(image.shape) == 3:
            gray = np.sum(image, axis=2)
        else:
            gray = image
        
        if gray.dtype != np.uint8:
            gray = (gray * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)
        
        foreground_mask = gray > self.bbox_threshold
        
        if np.any(foreground_mask):
            y_coords, x_coords = np.where(foreground_mask)
            x_min, x_max = int(np.min(x_coords)), int(np.max(x_coords))
            y_min, y_max = int(np.min(y_coords)), int(np.max(y_coords))
            height, width = gray.shape[:2]
            padding = 5
            return (max(0, x_min - padding), max(0, y_min - padding),
                    min(width - 1, x_max + padding), min(height - 1, y_max + padding))
        else:
            height, width = gray.shape[:2]
            return 0, 0, width-1, height-1

    def _get_foreground_edges(self, image: np.ndarray) -> np.ndarray:
        """获取前景物体的边缘"""
        foreground_mask = self._get_foreground_mask(image)
        
        contours, _ = cv2.findContours(foreground_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        edge_mask = np.zeros_like(foreground_mask, dtype=np.uint8)
        cv2.drawContours(edge_mask, contours, -1, 1, thickness=1)  
        
        return edge_mask.astype(np.bool_)

    def generate_mask_with_image_and_depth(self, image: np.ndarray, depth: Optional[np.ndarray] = None) -> np.ndarray:
        if random.random() > self.mask_prob:
            height, width = image.shape[:2]
            mask = np.ones((height, width), dtype=np.uint8)
            self.last_occlusion_info = {
                'half_ratio': None, 'half_side': None,
                'random_shapes_count': None, 'depth_threshold': None, 'depth_percentile': None
            }
            self.last_individual_masks = {
                'half_mask': mask.copy(), 'shapes_mask': mask.copy(), 'depth_mask': mask.copy()
            }
            return mask
        
        height, width = image.shape[:2]
        
        # 计算前景像素数量
        foreground_mask = self._get_foreground_mask(image)
        total_foreground_pixels = np.sum(foreground_mask)
        max_occlusion_pixels = int(total_foreground_pixels * 0.4)  #  40% 阈值
        
        # 循环生成遮挡，直到满足40%限制
        max_attempts = 10  # 最大尝试次数，避免无限循环
        for attempt in range(max_attempts):
            mask = np.ones((height, width), dtype=np.uint8)
            
            self.last_occlusion_info = {
                'half_ratio': None, 'half_side': None,
                'random_shapes_count': None, 'depth_threshold': None, 'depth_percentile': None
            }
            
            half_mask = np.ones((height, width), dtype=np.uint8)
            shapes_mask = np.ones((height, width), dtype=np.uint8)
            depth_mask = np.ones((height, width), dtype=np.uint8)
            
            # 生成半遮挡
            if random.random() < self.half_object_prob:
                half_mask = self._generate_half_object_mask_with_bbox(image)
            
            # 生成随机形状遮挡
            if random.random() < self.random_shapes_prob:
                edge_mask = self._get_foreground_edges(image)
                shapes_mask = self._generate_random_shapes_mask(height, width, edge_mask)
            
            if random.random() < self.depth_based_prob and depth is not None:
                depth_mask = self._generate_depth_based_mask(depth)
                mask = mask * depth_mask
            
            # 计算半遮挡和随机形状遮挡的总面积（仅在前景区域）
            combined_occlusion_mask = half_mask * shapes_mask
            occlusion_in_foreground = foreground_mask & (combined_occlusion_mask == 0)
            occluded_foreground_pixels = np.sum(occlusion_in_foreground)
            
            # 检查是否超过50%限制
            if occluded_foreground_pixels <= max_occlusion_pixels:
                # 满足条件，应用遮挡并退出循环
                mask = mask * half_mask * shapes_mask
                break
            
            # 如果是最后一次尝试，不加遮挡（完全放弃半遮挡和随机形状遮挡）
            # if attempt == max_attempts - 1:
            #     mask = np.ones((height, width), dtype=np.uint8)
            #     half_mask = mask.copy()
            #     shapes_mask = mask.copy()
        
        # if random.random() < self.depth_based_prob and depth is not None:
        #     depth_mask = self._generate_depth_based_mask(depth)
        #     mask = mask * depth_mask
        
        self.last_individual_masks = {
            'half_mask': half_mask, 'shapes_mask': shapes_mask, 'depth_mask': depth_mask
        }
        
        return mask

    def _generate_half_object_mask_with_bbox(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        mask = np.ones((height, width), dtype=np.uint8)
        x_min, y_min, x_max, y_max = self.detect_foreground_bbox(image)
        
        if x_max <= x_min or y_max <= y_min:
            return mask
        
        obj_width = x_max - x_min
        occlusion_side = random.choice(['left', 'right'])
        occlusion_ratio = random.uniform(0.1, 0.35)
        
        self.last_occlusion_info['half_ratio'] = occlusion_ratio
        self.last_occlusion_info['half_side'] = occlusion_side
        
        if occlusion_side == 'left':
            split_point = x_min + int(obj_width * occlusion_ratio)
            mask[y_min:y_max+1, x_min:split_point] = 0
        else:
            split_point = x_max - int(obj_width * occlusion_ratio)
            mask[y_min:y_max+1, split_point:x_max+1] = 0
        
        return mask

    def _generate_random_shapes_mask(self, height: int, width: int, edge_mask: Optional[np.ndarray] = None) -> np.ndarray:
        mask = np.ones((height, width), dtype=np.uint8)
        num_masks = random.randint(1, self.max_masks_per_image)
        self.last_occlusion_info['random_shapes_count'] = num_masks
        
        actual_count = 0  
        for _ in range(num_masks):
            shape_mask = self._generate_single_shape_mask(height, width)
            
            # 如果提供了边缘mask，只保留与边缘有交集的完整shape
            if edge_mask is not None:
                occlusion_areas = (shape_mask == 1)
                intersection = occlusion_areas & edge_mask
                intersection_pixels = np.sum(intersection)
                
                # 添加阈值：只有当交集像素数量大于某个值时才保留
                if intersection_pixels > 25:  # 至少50个像素的交集
                    mask *= (1 - shape_mask)
                    actual_count += 1
            else:
                mask *= (1 - shape_mask)
                actual_count += 1
        
        # 更新实际生成的mask数量
        self.last_occlusion_info['random_shapes_count'] = actual_count
        return mask

    def _generate_single_shape_mask(self, height: int, width: int) -> np.ndarray:
        rand_val = random.random()
        
        if rand_val < self.ellipse_ratio:
            return self._generate_irregular_ellipse_mask(height, width)
        elif rand_val < self.ellipse_ratio + self.geometric_ratio:
            shape_type = random.choice(['triangle', 'quadrilateral', 'polygon'])
            return getattr(self, f'_generate_irregular_{shape_type}_mask')(height, width)
        elif rand_val < self.ellipse_ratio + self.geometric_ratio + self.brush_stroke_ratio:
            return self._generate_brush_stroke_mask(height, width)
        else:
            return self._generate_random_irregular_mask(height, width)

    def _get_random_size_and_position(self, height: int, width: int) -> Tuple[int, int, int, int]:
        size_factor = random.uniform(self.min_mask_size, self.max_mask_size)
        mask_height = max(int(height * size_factor), 20)
        mask_width = max(int(width * size_factor), 20)
        center_x = random.randint(mask_width//2, width - mask_width//2)
        center_y = random.randint(mask_height//2, height - mask_height//2)
        return center_x, center_y, mask_width, mask_height

    def _generate_irregular_ellipse_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        center_x, center_y, mask_width, mask_height = self._get_random_size_and_position(height, width)
        
        axis_ratio = random.uniform(1.0, 3.0)
        major_axis = max(mask_width, mask_height)
        minor_axis = max(int(major_axis / axis_ratio), 10)
        major_axis = int(major_axis * random.uniform(0.8, 1.2))
        
        angle = random.uniform(0, 360)
        offset_x = random.randint(-int(major_axis * 0.1), int(major_axis * 0.1))
        offset_y = random.randint(-int(major_axis * 0.1), int(major_axis * 0.1))
        
        cv2.ellipse(mask, (center_x + offset_x, center_y + offset_y), 
                   (major_axis//2, minor_axis//2), angle, 0, 360, 1, -1)
        return mask

    def _generate_irregular_triangle_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        center_x, center_y, mask_width, mask_height = self._get_random_size_and_position(height, width)
        
        vertices = []
        for _ in range(3):
            angle = random.uniform(0, 2 * math.pi)
            radius = random.uniform(mask_width * 0.3, mask_width * 0.6)
            x = max(0, min(center_x + int(radius * math.cos(angle)), width-1))
            y = max(0, min(center_y + int(radius * math.sin(angle)), height-1))
            vertices.append([x, y])
        
        cv2.fillPoly(mask, [np.array(vertices, dtype=np.int32)], 1)
        return mask

    def _generate_irregular_quadrilateral_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        center_x, center_y, mask_width, mask_height = self._get_random_size_and_position(height, width)
        
        vertices = []
        for i in range(4):
            angle = i * math.pi / 2 + random.uniform(-0.5, 0.5)
            radius = random.uniform(mask_width * 0.3, mask_width * 0.7)
            x = max(0, min(center_x + int(radius * math.cos(angle)), width-1))
            y = max(0, min(center_y + int(radius * math.sin(angle)), height-1))
            vertices.append([x, y])
        
        cv2.fillPoly(mask, [np.array(vertices, dtype=np.int32)], 1)
        return mask

    def _generate_irregular_polygon_mask(self, height: int, width: int) -> np.ndarray:
        mask = np.zeros((height, width), dtype=np.uint8)
        center_x, center_y, mask_width, mask_height = self._get_random_size_and_position(height, width)
        
        num_vertices = random.randint(5, 8)
        vertices = []
        for i in range(num_vertices):
            angle = i * 2 * math.pi / num_vertices + random.uniform(-0.3, 0.3)
            radius = random.uniform(mask_width * 0.2, mask_width * 0.8)
            x = max(0, min(center_x + int(radius * math.cos(angle)), width-1))
            y = max(0, min(center_y + int(radius * math.sin(angle)), height-1))
            vertices.append([x, y])
        
        cv2.fillPoly(mask, [np.array(vertices, dtype=np.int32)], 1)
        return mask

    def _generate_brush_stroke_mask(self, height: int, width: int) -> np.ndarray:
        num_vertices = (4, 12)
        mean_angle = 2 * math.pi / 5
        angle_range = 2 * math.pi / 15
        brush_width = (50, 250)
        max_loops = 1
        
        img_h, img_w = height, width
        min_num_vertices, max_num_vertices = num_vertices
        min_width, max_width = brush_width

        average_radius = math.sqrt(img_h * img_h + img_w * img_w) / 8
        mask = Image.new('L', (img_w, img_h), 0)

        loop_num = np.random.randint(1, max_loops + 1)
        num_vertex_list = np.random.randint(min_num_vertices, max_num_vertices, size=loop_num)
        angle_min_list = np.random.uniform(0, angle_range, size=loop_num)
        angle_max_list = np.random.uniform(0, angle_range, size=loop_num)

        for loop_n in range(loop_num):
            num_vertex = num_vertex_list[loop_n]
            angle_min = mean_angle - angle_min_list[loop_n]
            angle_max = mean_angle + angle_max_list[loop_n]
            vertex = []

            angles = np.random.uniform(angle_min, angle_max, size=num_vertex)
            reverse_mask = (np.arange(num_vertex, dtype=np.float32) % 2) == 0
            angles[reverse_mask] = 2 * math.pi - angles[reverse_mask]

            h, w = mask.size
            vertex.append((np.random.randint(0, w), np.random.randint(0, h)))
            r_list = np.random.normal(loc=average_radius, scale=average_radius // 2, size=num_vertex)
            
            for i in range(num_vertex):
                r = np.clip(r_list[i], 0, 2 * average_radius)
                new_x = np.clip(vertex[-1][0] + r * math.cos(angles[i]), 0, w)
                new_y = np.clip(vertex[-1][1] + r * math.sin(angles[i]), 0, h)
                vertex.append((int(new_x), int(new_y)))
            
            draw = ImageDraw.Draw(mask)
            width = np.random.randint(min_width, max_width)
            draw.line(vertex, fill=1, width=width)
            for v in vertex:
                draw.ellipse((v[0] - width // 2, v[1] - width // 2,
                             v[0] + width // 2, v[1] + width // 2), fill=1)

        if np.random.normal() > 0:
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if np.random.normal() > 0:
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
        
        return np.array(mask).astype(np.uint8)

    def _generate_random_irregular_mask(self, height: int, width: int) -> np.ndarray:
        num_vertices = (0, 2)
        max_angle = 4
        length_range = (5, 80)
        brush_width = (5, 80)

        h, w = height, width
        mask = np.zeros((h, w), dtype=np.uint8)
        
        min_length, max_length = length_range
        min_num_vertices, max_num_vertices = num_vertices
        min_brush_width, max_brush_width = brush_width

        num_v = np.random.randint(min_num_vertices, max_num_vertices + 1)

        for i in range(num_v):
            start_x = np.random.randint(w)
            start_y = np.random.randint(h)
            direction_num = np.random.randint(1, 6)
            angle_list = np.random.randint(0, max_angle, size=direction_num)
            length_list = np.random.randint(min_length, max_length, size=direction_num)
            brush_width_list = np.random.randint(min_brush_width, max_brush_width, size=direction_num)
            
            for direct_n in range(direction_num):
                angle = 0.01 + angle_list[direct_n]
                if i % 2 == 0:
                    angle = 2 * math.pi - angle
                length = length_list[direct_n]
                brush_w = brush_width_list[direct_n]
                
                end_x = (start_x + length * np.sin(angle)).astype(np.int32)
                end_y = (start_y + length * np.cos(angle)).astype(np.int32)
                
                cv2.line(mask, (start_y, start_x), (end_y, end_x), 1, brush_w)
                start_x, start_y = end_x, end_y

        return mask

    def apply_mask_to_image(self, image: Union[np.ndarray, torch.Tensor], 
                           mask: Optional[np.ndarray] = None, fill_value: float = 0.0) -> Union[np.ndarray, torch.Tensor]:
        is_torch = isinstance(image, torch.Tensor)
        
        if is_torch:
            if image.dim() == 3 and image.shape[0] in [1, 3]:
                image_np = image.permute(1, 2, 0).detach().cpu().numpy()
            else:
                image_np = image.detach().cpu().numpy()
        else:
            image_np = image.copy()
        
        if mask is None:
            mask = self.generate_mask_with_image_and_depth(image_np)
        
        if len(image_np.shape) == 3:
            mask_3d = np.stack([mask] * image_np.shape[2], axis=2)
            masked_image = image_np * mask_3d + fill_value * (1 - mask_3d)
        else:
            masked_image = image_np * mask + fill_value * (1 - mask)
        
        if is_torch:
            masked_image_tensor = torch.from_numpy(masked_image).to(image.device)
            if image.dim() == 3 and image.shape[0] in [1, 3]:
                masked_image_tensor = masked_image_tensor.permute(2, 0, 1)
            return masked_image_tensor
        else:
            return masked_image

    def apply_mask_to_depth(self, depth: Union[np.ndarray, torch.Tensor], 
                       mask: np.ndarray, fill_value: float = 0.0) -> Union[np.ndarray, torch.Tensor]:
        is_torch = isinstance(depth, torch.Tensor)
        
        if is_torch:
            depth_np = depth.detach().cpu().numpy()
        else:
            depth_np = depth.copy()
        
        if len(depth_np.shape) == 3:
            depth_np = depth_np.squeeze()
        if len(mask.shape) == 3:
            mask = mask.squeeze()
        
        result_depth = depth_np.copy()
        
        if hasattr(self, 'last_individual_masks'):
            masks = self.last_individual_masks
            
            depth_occluded = (masks['depth_mask'] == 0)
            if self.last_occlusion_info.get('depth_threshold') is not None:
                occlusion_depth = self.last_occlusion_info['depth_threshold']
                result_depth[depth_occluded] = occlusion_depth
            
            half_occluded = (masks['half_mask'] == 0)
            shapes_occluded = (masks['shapes_mask'] == 0)
            
            result_depth[half_occluded] = 0.0
            result_depth[shapes_occluded] = 0.0
            
        else:
            result_depth = depth_np * mask + fill_value * (1 - mask)
        
        return torch.from_numpy(result_depth).to(depth.device) if is_torch else result_depth

    def _generate_depth_based_mask(self, depth: np.ndarray) -> np.ndarray:
        height, width = depth.shape[:2]
        mask = np.ones((height, width), dtype=np.uint8)
        
        if len(depth.shape) == 3:
            depth = depth.squeeze()
        
        valid_depth = depth[depth > 0]
        if len(valid_depth) == 0:
            return mask
        
        percentile = random.uniform(self.depth_percentile_range[0], self.depth_percentile_range[1])
        depth_threshold = np.percentile(valid_depth, percentile)
        
        self.last_occlusion_info['depth_threshold'] = depth_threshold
        self.last_occlusion_info['depth_percentile'] = percentile
        
        depth_mask = (depth == 0) | (depth >= depth_threshold)
        
        return depth_mask.astype(np.uint8)

    def _get_foreground_mask(self, image: np.ndarray) -> np.ndarray:
        """获取前景像素mask"""
        if len(image.shape) == 3:
            gray = np.sum(image, axis=2)
        else:
            gray = image
        
        if gray.dtype != np.uint8:
            gray = (gray * 255).astype(np.uint8) if gray.max() <= 1.0 else gray.astype(np.uint8)
        
        return gray > self.bbox_threshold


def create_default_mask_generator() -> MaskGenerator:
    return MaskGenerator(
        mask_prob=1.,  # 应用mask的概率
        min_mask_size=0.1,  # 随机形状最小mask尺寸（相对于图像的比例）
        max_mask_size=0.4,  # 随机形状最大mask尺寸
        shapes=['ellipse', 'triangle', 'quadrilateral', 'polygon'],  
        max_masks_per_image=10,  # 每张图像最多生成的mask数量
        ellipse_ratio=0.3,  # 1.1随机形状中椭圆形状的生成比例
        geometric_ratio=0.25,  # 1.2随机形状中（三边/四边/多边）形状的生成比例
        brush_stroke_ratio=0.25,  # 1.3随机形状中笔触形状的生成比例
        irregular_ratio=0.2,  # 1.4随机形状中不规则形状的生成比例
        half_object_prob=0.1,  # 1 半物体遮挡的概率
        random_shapes_prob=1,  # 2 随机形状遮挡的概率
        depth_based_prob=0.0,  # 3 基于深度的遮挡概率
        bbox_threshold=5,  # 半遮挡的前景检测的阈值
        depth_percentile_range=(0.0, 40.0),  # 深度阈值
    )