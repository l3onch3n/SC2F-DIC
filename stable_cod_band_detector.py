"""Detect finite-width branched cracks as stable COD discontinuity bands."""

from dataclasses import dataclass
import heapq
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class StableCodDetection:
    cod_magnitude: np.ndarray
    stable_score: np.ndarray
    initial_segments: np.ndarray
    centreline: np.ndarray
    band: np.ndarray
    boundary: np.ndarray


def _skeletonize_binary_np(binary: np.ndarray) -> np.ndarray:
    image = (np.asarray(binary) > 0).astype(np.uint8)
    if not image.any():
        return np.zeros_like(image, dtype=np.uint8)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return (
            cv2.ximgproc.thinning(image * 255) > 0
        ).astype(np.uint8)

    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            padded = np.pad(image, 1, mode="constant")
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            transitions = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            remove = (
                (image == 1)
                & (neighbours >= 2)
                & (neighbours <= 6)
                & (transitions == 1)
            )
            if phase == 0:
                remove &= (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                remove &= (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            if np.any(remove):
                image[remove] = 0
                changed = True
        if not image.any():
            break
    return image.astype(np.uint8)


def _line_kernel_xy(tangent_x: float, tangent_y: float, radius: int) -> np.ndarray:
    radius = max(int(radius), 1)
    size = 2 * radius + 1
    kernel = np.zeros((size, size), dtype=np.float32)
    centre = radius
    endpoint_1 = (
        int(round(centre - radius * tangent_x)),
        int(round(centre - radius * tangent_y)),
    )
    endpoint_2 = (
        int(round(centre + radius * tangent_x)),
        int(round(centre + radius * tangent_y)),
    )
    cv2.line(kernel, endpoint_1, endpoint_2, 1.0, 1, cv2.LINE_8)
    kernel_sum = float(kernel.sum())
    if kernel_sum <= 0.0:
        kernel[centre, centre] = 1.0
        kernel_sum = 1.0
    return kernel / kernel_sum


def multidirectional_stable_cod_np(
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    valid_mask: np.ndarray,
    side_offset_px: int = 4,
    direction_count: int = 8,
    tangent_support_radius_px: int = 7,
):
    """Return multi-directional COD magnitude, stability score, and tangent."""
    u = np.asarray(raw_u, dtype=np.float32)
    v = np.asarray(raw_v, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool).copy()
    if not (u.shape == v.shape == valid.shape):
        raise ValueError("raw_u, raw_v, and valid_mask must have the same shape")
    valid &= np.isfinite(u) & np.isfinite(v)
    if not valid.any():
        zeros = np.zeros(u.shape, dtype=np.float32)
        return zeros, zeros, zeros

    u_clean = cv2.GaussianBlur(np.nan_to_num(u), (0, 0), 0.8)
    v_clean = cv2.GaussianBlur(np.nan_to_num(v), (0, 0), 0.8)
    height, width = u.shape
    grid_y, grid_x = np.mgrid[:height, :width].astype(np.float32)
    offset = max(int(side_offset_px), 1)
    count = max(int(direction_count), 4)

    best_raw = np.zeros(u.shape, dtype=np.float32)
    best_cod = np.zeros(u.shape, dtype=np.float32)
    best_tangent = np.zeros(u.shape, dtype=np.float32)
    valid_u8 = valid.astype(np.uint8)

    for direction_index in range(count):
        normal_angle = math.pi * float(direction_index) / float(count)
        normal_x = math.cos(normal_angle)
        normal_y = math.sin(normal_angle)
        tangent_x = -normal_y
        tangent_y = normal_x
        map_x_plus = grid_x + float(offset) * normal_x
        map_y_plus = grid_y + float(offset) * normal_y
        map_x_minus = grid_x - float(offset) * normal_x
        map_y_minus = grid_y - float(offset) * normal_y

        def remap(field, map_x, map_y, interpolation):
            return cv2.remap(
                field,
                map_x,
                map_y,
                interpolation,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        u_plus = remap(u_clean, map_x_plus, map_y_plus, cv2.INTER_LINEAR)
        u_minus = remap(u_clean, map_x_minus, map_y_minus, cv2.INTER_LINEAR)
        v_plus = remap(v_clean, map_x_plus, map_y_plus, cv2.INTER_LINEAR)
        v_minus = remap(v_clean, map_x_minus, map_y_minus, cv2.INTER_LINEAR)
        valid_plus = remap(
            valid_u8,
            map_x_plus,
            map_y_plus,
            cv2.INTER_NEAREST,
        ) > 0
        valid_minus = remap(
            valid_u8,
            map_x_minus,
            map_y_minus,
            cv2.INTER_NEAREST,
        ) > 0
        sample_valid = valid & valid_plus & valid_minus
        cod = np.hypot(u_plus - u_minus, v_plus - v_minus).astype(np.float32)
        cod[~sample_valid] = 0.0

        line_kernel = _line_kernel_xy(
            tangent_x,
            tangent_y,
            tangent_support_radius_px,
        )
        support_numerator = cv2.filter2D(
            cod,
            cv2.CV_32F,
            line_kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        support_denominator = cv2.filter2D(
            sample_valid.astype(np.float32),
            cv2.CV_32F,
            line_kernel,
            borderType=cv2.BORDER_CONSTANT,
        )
        support = support_numerator / np.maximum(support_denominator, 1e-6)
        stable_raw = np.sqrt(np.maximum(cod * support, 0.0))
        stable_raw[~sample_valid] = 0.0

        update = stable_raw > best_raw
        best_raw[update] = stable_raw[update]
        best_cod[update] = cod[update]
        best_tangent[update] = float(normal_angle + 0.5 * math.pi)

    values = best_raw[valid]
    if values.size == 0 or float(np.max(values)) <= 0.0:
        return best_cod, np.zeros_like(best_cod), best_tangent
    baseline = float(np.median(values))
    mad = float(np.median(np.abs(values - baseline)))
    noise_floor = baseline + 2.5 * 1.4826 * mad
    high = float(np.quantile(values, 0.995))
    if high <= noise_floor + 1e-8:
        positive = values[values > noise_floor]
        high = float(np.max(positive)) if positive.size else float(np.max(values))
    denominator = max(high - noise_floor, 1e-6)
    stable_score = np.clip(
        (best_raw - noise_floor) / denominator,
        0.0,
        1.0,
    ).astype(np.float32)
    stable_score[~valid] = 0.0
    return best_cod, stable_score, best_tangent


def _normalise_cod_path_score_np(
    cod_magnitude: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    cod = np.asarray(cod_magnitude, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    values = cod[valid & np.isfinite(cod)]
    if values.size == 0 or float(np.max(values)) <= 0.0:
        return np.zeros(cod.shape, dtype=np.float32)
    baseline = float(np.median(values))
    mad = float(np.median(np.abs(values - baseline)))
    noise_floor = baseline + 2.5 * 1.4826 * mad
    high = float(np.quantile(values, 0.995))
    if high <= noise_floor + 1e-8:
        high = float(np.max(values))
    score = np.clip(
        (cod - noise_floor) / max(high - noise_floor, 1e-6),
        0.0,
        1.0,
    ).astype(np.float32)
    score[~valid] = 0.0
    return score


def _filter_stable_segments_np(
    stable_score: np.ndarray,
    cod_magnitude: np.ndarray,
    valid_mask: np.ndarray,
    weak_score_threshold: float,
    strong_score_threshold: float,
    min_segment_length_px: int,
    min_cod_magnitude_px: float,
    min_segment_aspect_ratio: float = 0.0,
    confirmation_cod_magnitude_px: float = 0.0,
    confirmation_fraction: float = 0.5,
    support_mask: np.ndarray = None,
) -> np.ndarray:
    valid = np.asarray(valid_mask, dtype=bool)
    score = np.asarray(stable_score, dtype=np.float32)
    cod = np.asarray(cod_magnitude, dtype=np.float32)
    if not (score.shape == cod.shape == valid.shape):
        raise ValueError(
            "stable_score, cod_magnitude, and valid_mask must match"
        )
    if support_mask is None:
        supported = valid
    else:
        supported = np.asarray(support_mask, dtype=bool)
        if supported.shape != valid.shape:
            raise ValueError("support_mask and valid_mask must match")
        supported &= valid
    cod_supported = np.isfinite(cod) & (
        cod >= float(min_cod_magnitude_px)
    )
    weak = (
        (score >= float(weak_score_threshold))
        & cod_supported
        & supported
    )
    strong = (
        (score >= float(strong_score_threshold))
        & cod_supported
        & supported
    )
    if not weak.any() or not strong.any():
        return np.zeros(score.shape, dtype=np.uint8)

    weak = cv2.morphologyEx(
        weak.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    weak = (
        (weak > 0)
        & cod_supported
        & supported
    ).astype(np.uint8)
    label_count, labels = cv2.connectedComponents(weak, connectivity=8)
    keep_band = np.zeros(score.shape, dtype=np.uint8)
    min_length = max(int(min_segment_length_px), 2)
    for label in range(1, label_count):
        component = labels == label
        if not np.any(component & strong):
            continue
        skeleton = _skeletonize_binary_np(component)
        main_path, main_path_length = _main_skeleton_path_np(skeleton)
        if main_path_length < float(min_length):
            continue
        robust_width = _median_normal_width_along_path_np(
            component,
            main_path,
        )
        aspect_ratio = main_path_length / max(robust_width, 1.0)
        if aspect_ratio < max(float(min_segment_aspect_ratio), 0.0):
            continue
        confirmation_cod = max(float(confirmation_cod_magnitude_px), 0.0)
        required_fraction = float(np.clip(confirmation_fraction, 0.0, 1.0))
        if confirmation_cod > 0.0 and required_fraction > 0.0:
            confirmed_fraction = float(
                np.mean(cod[skeleton > 0] >= confirmation_cod)
            )
            if confirmed_fraction < required_fraction:
                continue
        component_score = score[skeleton > 0]
        if component_score.size == 0:
            continue
        if float(np.mean(component_score)) < float(weak_score_threshold):
            continue
        keep_band[component] = 1
    return _skeletonize_binary_np(keep_band)


def _build_skeleton_graph_np(skeleton: np.ndarray):
    line = (np.asarray(skeleton) > 0).astype(np.uint8)
    points = np.argwhere(line > 0)
    index_map = np.full(line.shape, -1, dtype=np.int32)
    if points.size:
        index_map[points[:, 0], points[:, 1]] = np.arange(
            points.shape[0],
            dtype=np.int32,
        )
    adjacency = [[] for _ in range(points.shape[0])]
    height, width = line.shape
    for index, (y, x) in enumerate(points):
        y0 = max(int(y) - 1, 0)
        y1 = min(int(y) + 2, height)
        x0 = max(int(x) - 1, 0)
        x1 = min(int(x) + 2, width)
        neighbours = index_map[y0:y1, x0:x1].ravel()
        neighbours = neighbours[(neighbours >= 0) & (neighbours != index)]
        adjacency[index] = [int(value) for value in np.unique(neighbours)]
    return points, adjacency


def _skeleton_distances_np(points, adjacency, start_index):
    point_count = int(points.shape[0])
    distances = np.full(point_count, np.inf, dtype=np.float64)
    previous = np.full(point_count, -1, dtype=np.int32)
    start = int(start_index)
    distances[start] = 0.0
    queue = [(0.0, start)]
    while queue:
        distance, node = heapq.heappop(queue)
        if distance > distances[node] + 1e-12:
            continue
        for neighbour in adjacency[node]:
            delta = points[int(neighbour)].astype(np.float64) - points[node]
            candidate = distance + float(np.linalg.norm(delta))
            if candidate + 1e-12 >= distances[int(neighbour)]:
                continue
            distances[int(neighbour)] = candidate
            previous[int(neighbour)] = node
            heapq.heappush(queue, (candidate, int(neighbour)))
    return distances, previous


def _main_skeleton_path_np(skeleton: np.ndarray):
    """Return the longest endpoint-to-endpoint geodesic skeleton path."""
    points, adjacency = _build_skeleton_graph_np(skeleton)
    if points.shape[0] < 2:
        return np.empty((0, 2), dtype=np.int32), 0.0
    degrees = np.asarray([len(nodes) for nodes in adjacency], dtype=np.int32)
    endpoints = np.flatnonzero(degrees == 1)
    if endpoints.size < 2:
        return np.empty((0, 2), dtype=np.int32), 0.0

    distances, _ = _skeleton_distances_np(points, adjacency, endpoints[0])
    reachable = endpoints[np.isfinite(distances[endpoints])]
    if reachable.size < 2:
        return np.empty((0, 2), dtype=np.int32), 0.0
    first = int(reachable[np.argmax(distances[reachable])])
    distances, previous = _skeleton_distances_np(points, adjacency, first)
    reachable = endpoints[np.isfinite(distances[endpoints])]
    second = int(reachable[np.argmax(distances[reachable])])

    path_indices = []
    node = second
    while node >= 0:
        path_indices.append(node)
        if node == first:
            break
        node = int(previous[node])
    if not path_indices or path_indices[-1] != first:
        return np.empty((0, 2), dtype=np.int32), 0.0
    path_indices.reverse()
    return points[np.asarray(path_indices, dtype=np.int32)], float(
        distances[second]
    )


def _median_normal_width_along_path_np(component, path_yx, tangent_radius=4):
    """Measure robust strip width along local normals of the main path."""
    band = np.asarray(component, dtype=bool)
    path = np.asarray(path_yx, dtype=np.int32)
    if path.shape[0] < 2:
        return 1.0
    component_points = np.argwhere(band).astype(np.float64)
    if component_points.size == 0:
        return 1.0
    radius = max(int(tangent_radius), 1)
    widths = []
    for index, centre in enumerate(path):
        lower = max(index - radius, 0)
        upper = min(index + radius, path.shape[0] - 1)
        tangent = path[upper].astype(np.float64) - path[lower]
        norm = float(np.linalg.norm(tangent))
        if norm <= 1e-12:
            continue
        tangent /= norm
        normal = np.asarray([-tangent[1], tangent[0]], dtype=np.float64)
        offsets = component_points - centre.astype(np.float64)
        tangent_offsets = offsets @ tangent
        local = np.abs(tangent_offsets) <= float(radius)
        normal_offsets = offsets[local] @ normal
        if normal_offsets.size == 0:
            continue
        lower_width, upper_width = np.quantile(
            normal_offsets,
            [0.05, 0.95],
        )
        widths.append(float(upper_width - lower_width + 1.0))
    if not widths:
        return 1.0
    return float(np.median(np.asarray(widths, dtype=np.float64)))


def _endpoint_tangent_records_np(component: np.ndarray, radius_px: int = 8):
    points, adjacency = _build_skeleton_graph_np(component)
    if points.shape[0] < 2:
        return []
    degrees = np.asarray([len(nodes) for nodes in adjacency], dtype=np.int32)
    endpoints = np.flatnonzero(degrees == 1)
    forced_tangents = {}
    if endpoints.size < 2:
        xy = points[:, [1, 0]].astype(np.float64)
        centred = xy - xy.mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        axis = vh[0]
        projection = centred @ axis
        geometric_ends = np.asarray(
            (int(np.argmin(projection)), int(np.argmax(projection))),
            dtype=np.int32,
        )
        existing_endpoints = {int(index) for index in endpoints}
        if int(geometric_ends[0]) not in existing_endpoints:
            forced_tangents[int(geometric_ends[0])] = -axis
        if int(geometric_ends[1]) not in existing_endpoints:
            forced_tangents[int(geometric_ends[1])] = axis
        endpoints = np.unique(
            np.concatenate([endpoints.astype(np.int32), geometric_ends])
        )

    records = []
    for endpoint in endpoints:
        endpoint = int(endpoint)
        if endpoint in forced_tangents:
            endpoint_xy = points[endpoint, [1, 0]].astype(np.float64)
            outward = np.asarray(forced_tangents[endpoint], dtype=np.float64)
            outward /= max(float(np.linalg.norm(outward)), 1e-12)
            records.append((endpoint_xy, outward))
            continue
        visited = {int(endpoint)}
        frontier = [(int(endpoint), 0)]
        local_indices = []
        while frontier:
            node, depth = frontier.pop(0)
            local_indices.append(node)
            if depth >= max(int(radius_px), 1):
                continue
            for neighbour in adjacency[node]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    frontier.append((neighbour, depth + 1))
        endpoint_xy = points[int(endpoint), [1, 0]].astype(np.float64)
        local_xy = points[np.asarray(local_indices), :][:, [1, 0]].astype(
            np.float64
        )
        inward_reference = np.mean(local_xy[1:], axis=0) if local_xy.shape[0] > 1 else np.mean(
            points[:, [1, 0]].astype(np.float64),
            axis=0,
        )
        outward = endpoint_xy - inward_reference
        norm = float(np.linalg.norm(outward))
        if norm <= 1e-8:
            continue
        records.append((endpoint_xy, outward / norm))
    return records


def _maximum_cod_path_np(
    start_xy,
    end_xy,
    cod_score: np.ndarray,
    valid_mask: np.ndarray,
    angle_tolerance_deg: float,
    start_direction=None,
):
    """Find the maximum-COD path inside the fixed crack-tip search cone."""
    score = np.clip(np.asarray(cod_score, dtype=np.float32), 0.0, 1.0)
    valid = np.asarray(valid_mask, dtype=bool)
    height, width = score.shape
    start_x, start_y = (int(round(start_xy[0])), int(round(start_xy[1])))
    end_x, end_y = (int(round(end_xy[0])), int(round(end_xy[1])))
    direction = np.asarray([end_x - start_x, end_y - start_y], dtype=np.float64)
    distance = float(np.linalg.norm(direction))
    if distance <= 0.0:
        return [(start_y, start_x)]

    lateral_radius = max(
        4,
        int(math.ceil(0.5 * distance * math.tan(math.radians(angle_tolerance_deg)))),
    )
    x0 = max(min(start_x, end_x) - lateral_radius, 0)
    x1 = min(max(start_x, end_x) + lateral_radius + 1, width)
    y0 = max(min(start_y, end_y) - lateral_radius, 0)
    y1 = min(max(start_y, end_y) + lateral_radius + 1, height)
    local_score = score[y0:y1, x0:x1]
    local_valid = valid[y0:y1, x0:x1]
    start = (start_y - y0, start_x - x0)
    target = (end_y - y0, end_x - x0)
    if not (
        0 <= start[0] < local_score.shape[0]
        and 0 <= start[1] < local_score.shape[1]
        and 0 <= target[0] < local_score.shape[0]
        and 0 <= target[1] < local_score.shape[1]
    ):
        return []

    local_valid = local_valid.copy()
    local_valid[start] = True
    local_valid[target] = True
    if start_direction is not None:
        heading = np.asarray(start_direction, dtype=np.float64)
        heading /= max(float(np.linalg.norm(heading)), 1e-12)
        local_y, local_x = np.mgrid[
            y0:y1,
            x0:x1,
        ].astype(np.float64)
        offset_x = local_x - float(start_x)
        offset_y = local_y - float(start_y)
        radial_distance = np.hypot(offset_x, offset_y)
        forward_distance = offset_x * heading[0] + offset_y * heading[1]
        cone_cosine = math.cos(math.radians(float(angle_tolerance_deg)))
        direction_cosine = forward_distance / np.maximum(radial_distance, 1e-12)
        cone = (
            (radial_distance <= 1.15 * distance + 2.0)
            & (forward_distance >= 0.0)
            & (direction_cosine >= cone_cosine)
        )
        cone[start] = True
        cone[target] = True
        local_valid &= cone

    costs = np.full(local_score.shape, np.inf, dtype=np.float64)
    previous_y = np.full(local_score.shape, -1, dtype=np.int32)
    previous_x = np.full(local_score.shape, -1, dtype=np.int32)
    costs[start] = 0.0
    queue = [(0.0, int(start[0]), int(start[1]))]
    neighbours = (
        (-1, -1, math.sqrt(2.0)),
        (-1, 0, 1.0),
        (-1, 1, math.sqrt(2.0)),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, math.sqrt(2.0)),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
    )
    while queue:
        current_cost, y, x = heapq.heappop(queue)
        if current_cost != costs[y, x]:
            continue
        if (y, x) == target:
            break
        for delta_y, delta_x, step_length in neighbours:
            next_y = y + delta_y
            next_x = x + delta_x
            if not (
                0 <= next_y < local_score.shape[0]
                and 0 <= next_x < local_score.shape[1]
                and local_valid[next_y, next_x]
            ):
                continue
            evidence = float(local_score[next_y, next_x])
            step_cost = step_length * (1.0 + 4.0 * (1.0 - evidence))
            candidate_cost = current_cost + step_cost
            if candidate_cost >= costs[next_y, next_x]:
                continue
            costs[next_y, next_x] = candidate_cost
            previous_y[next_y, next_x] = y
            previous_x[next_y, next_x] = x
            heapq.heappush(queue, (candidate_cost, next_y, next_x))

    if not np.isfinite(costs[target]):
        return []
    path = []
    y, x = target
    while True:
        path.append((int(y + y0), int(x + x0)))
        if (y, x) == start:
            break
        parent_y = int(previous_y[y, x])
        parent_x = int(previous_x[y, x])
        if parent_y < 0 or parent_x < 0:
            return []
        y, x = parent_y, parent_x
    path.reverse()
    if len(path) > int(math.ceil(1.35 * distance)) + 2:
        return []
    return path


def _bridge_path_has_cod_support_np(
    path,
    cod_score: np.ndarray,
    original_skeleton: np.ndarray,
    start_xy,
    end_xy,
) -> bool:
    gap_values = np.asarray(
        [
            float(cod_score[y, x])
            for y, x in path
            if not original_skeleton[y, x]
        ],
        dtype=np.float64,
    )
    if gap_values.size == 0:
        return True
    start_x, start_y = np.rint(start_xy).astype(np.int32)
    end_x, end_y = np.rint(end_xy).astype(np.int32)
    endpoint_reference = min(
        float(cod_score[start_y, start_x]),
        float(cod_score[end_y, end_x]),
    )
    required_mean = max(
        0.05,
        0.20 * endpoint_reference,
    )
    return float(np.mean(gap_values)) > required_mean


def _component_connection_points_np(component: np.ndarray):
    """Return graph endpoints, including an isolated one-pixel segment."""
    records = _endpoint_tangent_records_np(component)
    if records:
        return [point for point, _ in records]
    points_yx = np.argwhere(np.asarray(component) > 0)
    if points_yx.shape[0] == 1:
        return [points_yx[0, [1, 0]].astype(np.float64)]
    return []


def link_cod_segments_isotropic_np(
    segment_skeleton: np.ndarray,
    cod_score: np.ndarray,
    valid_mask: np.ndarray,
    max_gap_px: int = 20,
) -> np.ndarray:
    """Repair short supported gaps without assuming a crack direction."""
    skeleton = (np.asarray(segment_skeleton) > 0).astype(np.uint8)
    score = np.asarray(cod_score, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool)
    if not (skeleton.shape == score.shape == valid.shape):
        raise ValueError("segment_skeleton, cod_score, and valid_mask must match")

    result = skeleton.copy()
    maximum_distance = max(float(max_gap_px), 0.0)
    while True:
        label_count, labels = cv2.connectedComponents(result, connectivity=8)
        if label_count <= 2:
            break

        points_by_label = {}
        for label in range(1, label_count):
            component = (labels == label).astype(np.uint8)
            points_by_label[label] = _component_connection_points_np(component)

        candidates = []
        for first_label in range(1, label_count):
            for second_label in range(first_label + 1, label_count):
                for first_xy in points_by_label[first_label]:
                    for second_xy in points_by_label[second_label]:
                        distance = float(np.linalg.norm(second_xy - first_xy))
                        if 1.0 < distance <= maximum_distance:
                            candidates.append(
                                (distance, first_xy, second_xy)
                            )
        connected = False
        for _, first_xy, second_xy in sorted(
            candidates,
            key=lambda candidate: candidate[0],
        ):
            path = _maximum_cod_path_np(
                first_xy,
                second_xy,
                score,
                valid,
                angle_tolerance_deg=45.0,
                start_direction=None,
            )
            if not path or not _bridge_path_has_cod_support_np(
                path,
                score,
                result,
                first_xy,
                second_xy,
            ):
                continue
            for y, x in path:
                result[y, x] = 1
            connected = True
            break
        if not connected:
            break
    return result


def keep_primary_crack_network_np(skeleton: np.ndarray) -> np.ndarray:
    """Keep the connected network with the longest geodesic main path."""
    line = (np.asarray(skeleton) > 0).astype(np.uint8)
    label_count, labels = cv2.connectedComponents(line, connectivity=8)
    if label_count <= 2:
        return line

    best_label = 0
    best_key = (-1.0, -1)
    for label in range(1, label_count):
        component = (labels == label).astype(np.uint8)
        _, path_length = _main_skeleton_path_np(component)
        key = (float(path_length), int(component.sum()))
        if key > best_key:
            best_label = label
            best_key = key
    return (labels == best_label).astype(np.uint8)


def _longest_smooth_main_path_np(
    path_yx: np.ndarray,
    max_turn_angle_deg: float,
    tangent_window_px: int,
) -> np.ndarray:
    """Split at sharp turns and retain the longest smooth main-path segment."""
    path = np.asarray(path_yx, dtype=np.int32)
    window = max(int(tangent_window_px), 2)
    if path.shape[0] < 2 * window + 1:
        return path.copy()

    tolerance = float(np.clip(max_turn_angle_deg, 0.0, 180.0))
    violations = []
    turn_angles = {}
    for index in range(window, path.shape[0] - window):
        incoming_yx = (
            path[index].astype(np.float64)
            - path[index - window].astype(np.float64)
        )
        outgoing_yx = (
            path[index + window].astype(np.float64)
            - path[index].astype(np.float64)
        )
        denominator = float(
            np.linalg.norm(incoming_yx) * np.linalg.norm(outgoing_yx)
        )
        if denominator <= 1e-12:
            continue
        cosine = float(
            np.clip(
                np.dot(incoming_yx, outgoing_yx) / denominator,
                -1.0,
                1.0,
            )
        )
        angle = math.degrees(math.acos(cosine))
        if angle > tolerance:
            violations.append(index)
            turn_angles[index] = angle
    if not violations:
        return path.copy()

    groups = []
    current = [violations[0]]
    for index in violations[1:]:
        if index == current[-1] + 1:
            current.append(index)
        else:
            groups.append(current)
            current = [index]
    groups.append(current)
    cuts = sorted(
        max(group, key=lambda index: turn_angles[index])
        for group in groups
    )

    segments = []
    start = 0
    for cut in cuts:
        if cut + 1 - start >= 2:
            segments.append(path[start:cut + 1])
        start = cut + 1
    if path.shape[0] - start >= 2:
        segments.append(path[start:])
    if not segments:
        return path.copy()

    def path_length(segment):
        differences = np.diff(segment.astype(np.float64), axis=0)
        return float(np.linalg.norm(differences, axis=1).sum())

    return max(segments, key=path_length).copy()


def prune_large_angle_initial_branches_np(
    skeleton: np.ndarray,
    max_angle_deg: float = 15.0,
    direction_sample_length_px: int = 8,
    main_path_max_turn_angle_deg: float = 30.0,
    main_path_direction_sample_length_px: int = 20,
) -> np.ndarray:
    """Remove initial branches whose root direction is too steep to the trunk."""
    line = (np.asarray(skeleton) > 0).astype(np.uint8)
    if not line.any():
        return line
    tolerance = float(np.clip(max_angle_deg, 0.0, 90.0))
    sample_length = max(int(direction_sample_length_px), 2)
    label_count, labels = cv2.connectedComponents(line, connectivity=8)
    output = np.zeros_like(line, dtype=np.uint8)

    for label in range(1, label_count):
        component = (labels == label).astype(np.uint8)
        original_main_path, _ = _main_skeleton_path_np(component)
        if original_main_path.shape[0] < 2:
            output = np.maximum(output, component)
            continue
        main_path = _longest_smooth_main_path_np(
            original_main_path,
            max_turn_angle_deg=main_path_max_turn_angle_deg,
            tangent_window_px=main_path_direction_sample_length_px,
        )
        original_main_mask = np.zeros_like(component, dtype=np.uint8)
        original_main_mask[
            original_main_path[:, 0],
            original_main_path[:, 1],
        ] = 1
        main_mask = np.zeros_like(component, dtype=np.uint8)
        main_mask[main_path[:, 0], main_path[:, 1]] = 1
        kept = main_mask.copy()
        branches = component & (original_main_mask == 0)
        branch_count, branch_labels = cv2.connectedComponents(
            branches.astype(np.uint8),
            connectivity=8,
        )
        main_index = {
            (int(y), int(x)): index
            for index, (y, x) in enumerate(main_path)
        }
        neighbourhood_kernel = np.ones((3, 3), dtype=np.uint8)

        for branch_label in range(1, branch_count):
            branch = branch_labels == branch_label
            contact = (
                cv2.dilate(
                    branch.astype(np.uint8),
                    neighbourhood_kernel,
                    iterations=1,
                )
                & main_mask
            ) > 0
            contact_indices = sorted(
                main_index[(int(y), int(x))]
                for y, x in np.argwhere(contact)
                if (int(y), int(x)) in main_index
            )
            if not contact_indices:
                kept[branch] = 1
                continue
            anchor_index = int(np.median(contact_indices))
            lower = max(anchor_index - sample_length, 0)
            upper = min(anchor_index + sample_length, main_path.shape[0] - 1)
            tangent_yx = (
                main_path[upper].astype(np.float64)
                - main_path[lower].astype(np.float64)
            )
            tangent_xy = tangent_yx[[1, 0]]
            tangent_norm = float(np.linalg.norm(tangent_xy))
            if tangent_norm <= 1e-12:
                kept[branch] = 1
                continue

            anchor_yx = main_path[anchor_index].astype(np.float64)
            branch_points = np.argwhere(branch).astype(np.float64)
            offsets_yx = branch_points - anchor_yx
            distances = np.linalg.norm(offsets_yx, axis=1)
            local = (distances >= 2.0) & (
                distances <= float(sample_length) + 0.75
            )
            candidates = np.flatnonzero(local)
            if candidates.size == 0:
                candidates = np.flatnonzero(distances >= 2.0)
            if candidates.size == 0:
                continue
            direction_index = int(candidates[np.argmax(distances[candidates])])
            branch_xy = offsets_yx[direction_index, [1, 0]]
            branch_norm = float(np.linalg.norm(branch_xy))
            cosine = abs(float(np.dot(branch_xy, tangent_xy))) / max(
                branch_norm * tangent_norm,
                1e-12,
            )
            angle = math.degrees(math.acos(float(np.clip(cosine, 0.0, 1.0))))
            if angle <= tolerance:
                kept[branch] = 1
        output = np.maximum(output, kept)
    return output


def prune_short_weak_branches_np(
    skeleton: np.ndarray,
    cod_score: np.ndarray,
    min_branch_length_px: int = 15,
    min_branch_fraction: float = 0.06,
    branch_cod_fraction: float = 0.30,
) -> np.ndarray:
    """Remove terminal paths that are short or weak relative to the main crack."""
    result = (np.asarray(skeleton) > 0).astype(np.uint8)
    score = np.asarray(cod_score, dtype=np.float32)
    if result.shape != score.shape:
        raise ValueError("skeleton and cod_score must have the same shape")
    if not result.any():
        return result

    label_count, labels = cv2.connectedComponents(result, connectivity=8)
    if label_count > 2:
        pruned_networks = np.zeros_like(result, dtype=np.uint8)
        for label in range(1, label_count):
            component = (labels == label).astype(np.uint8)
            component_pruned = prune_short_weak_branches_np(
                component,
                score,
                min_branch_length_px=min_branch_length_px,
                min_branch_fraction=min_branch_fraction,
                branch_cod_fraction=branch_cod_fraction,
            )
            pruned_networks = np.maximum(pruned_networks, component_pruned)
        return pruned_networks

    while True:
        points, adjacency = _build_skeleton_graph_np(result)
        if points.shape[0] < 3:
            break
        degrees = np.asarray([len(nodes) for nodes in adjacency], dtype=np.int32)
        endpoints = np.flatnonzero(degrees == 1)
        if endpoints.size <= 2:
            break

        endpoint_xy = points[endpoints][:, [1, 0]].astype(np.float64)
        pair_distance = np.sum(
            (endpoint_xy[:, None, :] - endpoint_xy[None, :, :]) ** 2,
            axis=2,
        )
        main_pair = np.unravel_index(int(np.argmax(pair_distance)), pair_distance.shape)
        protected = {
            int(endpoints[int(main_pair[0])]),
            int(endpoints[int(main_pair[1])]),
        }
        main_span = math.sqrt(float(pair_distance[main_pair]))
        minimum_length = max(
            int(min_branch_length_px),
            int(math.ceil(float(min_branch_fraction) * main_span)),
        )
        skeleton_scores = score[result > 0]
        positive_scores = skeleton_scores[skeleton_scores > 0.0]
        reference_score = (
            float(np.median(positive_scores)) if positive_scores.size else 0.0
        )

        remove_indices = set()
        for endpoint in endpoints:
            endpoint = int(endpoint)
            if endpoint in protected:
                continue
            path = [endpoint]
            previous = -1
            current = endpoint
            junction_reached = False
            while True:
                next_nodes = [
                    node for node in adjacency[current]
                    if node != previous
                ]
                if not next_nodes:
                    break
                if len(next_nodes) > 1:
                    junction_reached = True
                    break
                next_node = int(next_nodes[0])
                path.append(next_node)
                if degrees[next_node] >= 3:
                    junction_reached = True
                    break
                previous, current = current, next_node
            if not junction_reached:
                continue
            branch_points = points[np.asarray(path[:-1], dtype=np.int32)]
            branch_values = score[branch_points[:, 0], branch_points[:, 1]]
            positive_branch = branch_values[branch_values > 0.0]
            branch_score = (
                float(np.mean(positive_branch)) if positive_branch.size else 0.0
            )
            too_short = len(path) - 1 < minimum_length
            too_weak = (
                reference_score > 0.0
                and branch_score < float(branch_cod_fraction) * reference_score
            )
            if too_short or too_weak:
                remove_indices.update(path[:-1])
        if not remove_indices:
            break
        remove_points = points[np.asarray(sorted(remove_indices), dtype=np.int32)]
        result[remove_points[:, 0], remove_points[:, 1]] = 0
    return result


def _local_skeleton_normal_xy_np(
    skeleton: np.ndarray,
    y: int,
    x: int,
    radius_px: int = 5,
):
    line = np.asarray(skeleton) > 0
    height, width = line.shape
    radius = max(int(radius_px), 1)
    y0 = max(int(y) - radius, 0)
    y1 = min(int(y) + radius + 1, height)
    x0 = max(int(x) - radius, 0)
    x1 = min(int(x) + radius + 1, width)
    rows, columns = np.nonzero(line[y0:y1, x0:x1])
    points = np.column_stack([columns + x0, rows + y0]).astype(np.float64)
    if points.shape[0] < 2:
        return 0.0, 1.0
    centred = points - points.mean(axis=0, keepdims=True)
    covariance = centred.T @ centred
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    tangent = eigenvectors[:, int(np.argmax(eigenvalues))]
    tangent /= max(float(np.linalg.norm(tangent)), 1e-12)
    return float(-tangent[1]), float(tangent[0])


def measure_crack_band_width_np(
    centreline: np.ndarray,
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    valid_mask: np.ndarray,
    max_half_width_px: int = 14,
    local_peak_fraction: float = 0.20,
    baseline_multiplier: float = 2.0,
) -> np.ndarray:
    """Measure the contiguous displacement-jump width across each local normal."""
    line = np.asarray(centreline) > 0
    u = np.asarray(raw_u, dtype=np.float32)
    v = np.asarray(raw_v, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool).copy()
    if not (line.shape == u.shape == v.shape == valid.shape):
        raise ValueError("centreline, raw_u, raw_v, and valid_mask must match")
    valid &= np.isfinite(u) & np.isfinite(v)
    height, width = line.shape
    output = np.zeros(line.shape, dtype=np.uint8)
    radius = max(int(max_half_width_px), 1)

    for centre_y, centre_x in np.argwhere(line):
        normal_x, normal_y = _local_skeleton_normal_xy_np(
            line,
            int(centre_y),
            int(centre_x),
        )
        ordered_points = []
        seen = set()
        for offset in range(-radius, radius + 1):
            x = int(round(float(centre_x) + offset * normal_x))
            y = int(round(float(centre_y) + offset * normal_y))
            if not (0 <= x < width and 0 <= y < height and valid[y, x]):
                ordered_points.append(None)
                continue
            point = (y, x)
            if point in seen:
                continue
            seen.add(point)
            ordered_points.append(point)
        if len(ordered_points) < 2:
            output[int(centre_y), int(centre_x)] = 1
            continue

        jumps = np.zeros(len(ordered_points) - 1, dtype=np.float32)
        jump_valid = np.zeros(len(jumps), dtype=bool)
        for index in range(len(jumps)):
            first = ordered_points[index]
            second = ordered_points[index + 1]
            if first is None or second is None:
                continue
            first_y, first_x = first
            second_y, second_x = second
            jumps[index] = math.hypot(
                float(u[second_y, second_x] - u[first_y, first_x]),
                float(v[second_y, second_x] - v[first_y, first_x]),
            )
            jump_valid[index] = True
        valid_jumps = jumps[jump_valid]
        if valid_jumps.size == 0 or float(valid_jumps.max()) <= 0.0:
            output[int(centre_y), int(centre_x)] = 1
            continue
        peak = float(valid_jumps.max())
        baseline = float(np.median(valid_jumps))
        threshold = max(
            float(local_peak_fraction) * peak,
            float(baseline_multiplier) * baseline,
        )
        active = jump_valid & (jumps >= threshold)
        if not active.any():
            output[int(centre_y), int(centre_x)] = 1
            continue

        centre_pair = max(min(radius - 1, len(jumps) - 1), 0)
        active_indices = np.flatnonzero(active)
        selected = int(
            active_indices[
                np.argmin(
                    np.abs(active_indices - centre_pair)
                    - 1e-3 * jumps[active_indices]
                )
            ]
        )
        start = selected
        stop = selected
        while start > 0 and active[start - 1]:
            start -= 1
        while stop + 1 < active.size and active[stop + 1]:
            stop += 1
        for point in ordered_points[start:stop + 2]:
            if point is not None:
                output[point] = 1
        output[int(centre_y), int(centre_x)] = 1
    output[~valid] = 0
    return output


def fill_enclosed_crack_band_np(
    crack_band: np.ndarray,
    valid_mask: np.ndarray = None,
) -> np.ndarray:
    """Fill every background region fully enclosed by the finite-width band."""
    band = (np.asarray(crack_band) > 0).astype(np.uint8)
    if band.ndim != 2:
        raise ValueError("crack_band must be a two-dimensional array")
    padded = np.pad(band, 1, mode="constant", constant_values=0)
    background = (padded == 0).astype(np.uint8)
    flood_mask = np.zeros(
        (background.shape[0] + 2, background.shape[1] + 2),
        dtype=np.uint8,
    )
    flooded = background.copy()
    cv2.floodFill(
        flooded,
        flood_mask,
        seedPoint=(0, 0),
        newVal=2,
        flags=4,
    )
    holes = (background == 1) & (flooded != 2)
    filled = np.maximum(padded, holes.astype(np.uint8))[1:-1, 1:-1]
    if valid_mask is not None:
        valid = np.asarray(valid_mask, dtype=bool)
        if valid.shape != filled.shape:
            raise ValueError("valid_mask must have the same shape as crack_band")
        filled[~valid] = 0
    return filled.astype(np.uint8)


def detect_stable_cod_crack_np(
    raw_u: np.ndarray,
    raw_v: np.ndarray,
    valid_mask: np.ndarray,
    angle_tolerance_deg: float = 30.0,
    min_segment_length_px: int = 10,
    min_cod_magnitude_px: float = 1.0,
    min_segment_aspect_ratio: float = 0.0,
    min_branch_length_px: int = 15,
    min_branch_fraction: float = 0.06,
    branch_cod_fraction: float = 0.30,
    weak_score_threshold: float = 0.20,
    strong_score_threshold: float = 0.55,
    band_max_half_width_px: int = 14,
    band_local_peak_fraction: float = 0.20,
    band_baseline_multiplier: float = 2.0,
    confirmation_cod_magnitude_px: float = 0.0,
    confirmation_fraction: float = 0.5,
    initial_segment_support_mask: np.ndarray = None,
    max_repair_gap_px: int = 20,
) -> StableCodDetection:
    """Detect, bridge, prune, and widen a stable COD crack network."""
    u = np.asarray(raw_u, dtype=np.float32)
    v = np.asarray(raw_v, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool).copy()
    if not (u.shape == v.shape == valid.shape):
        raise ValueError("raw_u, raw_v, and valid_mask must have the same shape")
    valid &= np.isfinite(u) & np.isfinite(v)

    cod, stable_score, _ = multidirectional_stable_cod_np(
        u,
        v,
        valid,
    )
    cod_path_score = _normalise_cod_path_score_np(cod, valid)
    initial_segments = _filter_stable_segments_np(
        stable_score,
        cod,
        valid,
        weak_score_threshold,
        strong_score_threshold,
        min_segment_length_px,
        min_cod_magnitude_px,
        min_segment_aspect_ratio,
        confirmation_cod_magnitude_px,
        confirmation_fraction,
        initial_segment_support_mask,
    )
    initial_segments = prune_large_angle_initial_branches_np(
        initial_segments,
        max_angle_deg=angle_tolerance_deg,
    )
    linked = link_cod_segments_isotropic_np(
        initial_segments,
        cod_path_score,
        valid,
        max_gap_px=max_repair_gap_px,
    )
    linked = _skeletonize_binary_np(linked)
    centreline = prune_short_weak_branches_np(
        linked,
        stable_score,
        min_branch_length_px=min_branch_length_px,
        min_branch_fraction=min_branch_fraction,
        branch_cod_fraction=branch_cod_fraction,
    )
    centreline = keep_primary_crack_network_np(centreline)
    band = measure_crack_band_width_np(
        centreline,
        u,
        v,
        valid,
        max_half_width_px=band_max_half_width_px,
        local_peak_fraction=band_local_peak_fraction,
        baseline_multiplier=band_baseline_multiplier,
    )
    band = np.maximum(band, centreline).astype(np.uint8)
    band = fill_enclosed_crack_band_np(band, valid)
    band_label_count, band_labels = cv2.connectedComponents(
        band,
        connectivity=8,
    )
    if band_label_count > 1:
        centreline_labels = np.unique(band_labels[centreline > 0])
        centreline_labels = centreline_labels[centreline_labels > 0]
        band = np.isin(band_labels, centreline_labels).astype(np.uint8)
    eroded = cv2.erode(
        band,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    boundary = ((band > 0) & (eroded == 0)).astype(np.uint8)
    return StableCodDetection(
        cod_magnitude=cod.astype(np.float32),
        stable_score=stable_score.astype(np.float32),
        initial_segments=initial_segments.astype(np.uint8),
        centreline=centreline.astype(np.uint8),
        band=band.astype(np.uint8),
        boundary=boundary,
    )
