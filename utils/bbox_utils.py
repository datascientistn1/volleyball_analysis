def get_center_of_bbox(bbox):
    """Calculate the center point of a bounding box.

    Args:
        bbox: Tuple of (x1, y1, x2, y2) coordinates

    Returns:
        Tuple of (center_x, center_y) as integers
    """
    return (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))

def measure_distance(p1, p2):
    """Calculate Euclidean distance between two points.

    Args:
        p1: First point as (x, y) tuple
        p2: Second point as (x, y) tuple

    Returns:
        Float distance between the points
    """
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

def get_foot_position(bbox):
    """Get the foot position (bottom center) of a bounding box.

    Args:
        bbox: Tuple of (x1, y1, x2, y2) coordinates

    Returns:
        Tuple of (center_x, bottom_y) as integers
    """
    x1, y1, x2, y2 = bbox
    return (int((x1 + x2) / 2), y2)

def get_closest_keypoint_index(point, keypoints, keypoint_indices):
    """Find the closest keypoint to a given point based on vertical distance.

    Args:
        point: Target point as (x, y) tuple
        keypoints: Flattened list of keypoint coordinates [x1, y1, x2, y2, ...]
        keypoint_indices: List of keypoint indices to consider

    Returns:
        Index of the closest keypoint
    """
    closest_distance = float('inf')
    key_point_ind = keypoint_indices[0]
    for keypoint_indix in keypoint_indices:
        keypoint = keypoints[keypoint_indix*2], keypoints[keypoint_indix*2+1]
        distance = abs(point[1] - keypoint[1])

        if distance < closest_distance:
            closest_distance = distance
            key_point_ind = keypoint_indix

    return key_point_ind

def get_height_of_bbox(bbox):
    """Calculate the height of a bounding box.

    Args:
        bbox: Tuple of (x1, y1, x2, y2) coordinates

    Returns:
        Height of the bounding box as integer
    """
    return bbox[3] - bbox[1]

def measure_xy_distance(p1, p2):
    """Measure the absolute distance between two points in x and y dimensions.

    Args:
        p1: First point as (x, y) tuple
        p2: Second point as (x, y) tuple

    Returns:
        Tuple of (x_distance, y_distance)
    """
    return abs(p1[0] - p2[0]), abs(p1[1] - p2[1])