import numpy as np
from scipy.optimize import linear_sum_assignment

def convert_bbox_to_z(bbox):
    """
    Takes a bounding box in the form [x1,y1,x2,y2] and returns z in the form
    [x, y, s, r] where x,y is the centre of the box and s is the scale/area and r is
    the aspect ratio.
    """
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w/2.
    y = bbox[1] + h/2.
    s = w * h    # scale is area
    r = w / float(h) if h > 0 else 0
    return np.array([x, y, s, r]).reshape((4, 1))

def convert_x_to_bbox(x, score=None):
    """
    Takes a state vector x [x, y, s, r, x_dot, y_dot, s_dot] and returns a bounding box in the form
    [x1, y1, x2, y2].
    """
    w = np.sqrt(x[2] * x[3])
    h = x[2] / w if w > 0 else 0
    x1 = x[0] - w/2.
    y1 = x[1] - h/2.
    x2 = x[0] + w/2.
    y2 = x[1] + h/2.
    
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    else:
        return np.array([x1, y1, x2, y2, score]).reshape((1, 5))

def iou_batch(bboxes1, bboxes2):
    """
    Computes IoU between two sets of bounding boxes.
    bboxes1: shape (N, 4)
    bboxes2: shape (M, 4)
    Returns: matrix of shape (N, M) containing IoU values
    """
    bboxes1 = np.expand_dims(bboxes1, 1) # N, 1, 4
    bboxes2 = np.expand_dims(bboxes2, 0) # 1, M, 4
    
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    
    wh = w * h
    
    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
    
    iou = wh / (area1 + area2 - wh + 1e-12)
    return iou


class KalmanFilter:
    """
    A simple, robust Linear Kalman Filter implementation.
    """
    def __init__(self, x_dim, z_dim):
        self.x_dim = x_dim
        self.z_dim = z_dim
        
        self.x = np.zeros((x_dim, 1)) # State vector
        self.P = np.eye(x_dim)        # State uncertainty covariance
        self.F = np.eye(x_dim)        # State transition matrix
        self.H = np.zeros((z_dim, x_dim)) # Measurement matrix
        self.R = np.eye(z_dim)        # Measurement noise covariance
        self.Q = np.eye(x_dim)        # Process noise covariance
        
    def predict(self):
        self.x = np.dot(self.F, self.x)
        self.P = np.dot(self.F, np.dot(self.P, self.F.T)) + self.Q
        return self.x
        
    def update(self, z):
        # S = H * P * H^T + R
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        # K = P * H^T * S^-1
        K = np.dot(self.P, np.dot(self.H.T, np.linalg.inv(S)))
        # y = z - H * x (residual)
        y = z - np.dot(self.H, self.x)
        # x = x + K * y
        self.x = self.x + np.dot(K, y)
        # P = (I - K * H) * P
        I = np.eye(self.x_dim)
        self.P = np.dot(I - np.dot(K, self.H), self.P)


class KalmanBoxTracker:
    """
    This class represents the internal state of individual tracked objects observed as bbox.
    """
    count = 0
    
    def __init__(self, bbox, class_id=0, score=1.0):
        """
        Initialises a tracker using initial bounding box.
        """
        # define constant velocity model
        self.kf = KalmanFilter(x_dim=7, z_dim=4)
        
        # State Transition Matrix F
        self.kf.F = np.array([
            [1, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1]
        ])
        
        # Measurement Matrix H
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0]
        ])
        
        # Noise Covariances
        self.kf.R[2:, 2:] *= 10.0 # Higher uncertainty for size & aspect ratio measurements
        self.kf.P[4:, 4:] *= 1000.0 # Give high uncertainty to the initial velocities
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01
        
        self.kf.x[:4] = convert_bbox_to_z(bbox)
        
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.class_id = int(class_id)
        self.score = float(score)
        
    def update(self, bbox, class_id=0, score=1.0):
        """
        Updates the state vector with observed bbox.
        """
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.class_id = int(class_id)
        self.score = float(score)
        self.kf.update(convert_bbox_to_z(bbox))
        
    def predict(self):
        """
        Advances the state vector and returns the predicted bounding box estimate.
        """
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
            
        self.kf.predict()
        self.age += 1
        
        if self.time_since_update > 0:
            self.hit_streak = 0
            
        self.time_since_update += 1
        self.history.append(convert_x_to_bbox(self.kf.x))
        return self.history[-1][0]
        
    def get_state(self):
        """
        Returns the current bounding box estimate.
        """
        return convert_x_to_bbox(self.kf.x)[0]


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assigns detections to tracked object (both represented as bounding boxes).
    Returns 3 lists of matches, unmatched_detections and unmatched_trackers.
    """
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
        
    iou_matrix = iou_batch(detections, trackers)
    
    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold)
        if a.sum() == 1:
            matched_indices = np.array([[np.where(a)[0][0], np.where(a)[1][0]]])
        else:
            # We want to maximize sum of IoUs, which is equivalent to minimizing negative IoUs
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_indices = np.transpose(np.vstack((row_ind, col_ind)))
    else:
        matched_indices = np.empty((0, 2), dtype=int)
        
    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
            
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)
            
    # filter out matched boxes with low IOU
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < iou_threshold:
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
            
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)
        
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)


class Sort:
    """
    The main Sort tracker manager class.
    """
    def __init__(self, max_age=3, min_hits=1, iou_threshold=0.3):
        """
        Sets key parameters for SORT.
        max_age: Maximum frames to keep a track alive without updates.
        min_hits: Minimum consecutive detections before a track is active/displayed.
        iou_threshold: Minimum IoU for matching detection to a track.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        
    def update(self, dets, class_ids=None, scores=None):
        """
        Params:
          dets - a numpy array of detections in the format [[x1,y1,x2,y2],...]
          class_ids - array of class IDs corresponding to the detections
          scores - array of confidence scores corresponding to the detections
        Requires: this method must be called once for each frame even with empty detections.
        Returns a similar array where the last column is the object ID, class ID and score:
          [[x1,y1,x2,y2,id,class_id,score],...]
        """
        self.frame_count += 1
        
        # Handle default parameter values
        if class_ids is None:
            class_ids = np.zeros(len(dets))
        if scores is None:
            scores = np.ones(len(dets))
            
        # Get predicted locations from existing trackers
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        ret = []
        
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[t, :] = [pos[0], pos[1], pos[2], pos[3]]
            if np.any(np.isnan(pos)):
                to_del.append(t)
                
        # Clean up corrupted trackers
        self.trackers = [self.trackers[i] for i in range(len(self.trackers)) if i not in to_del]
        trks = np.delete(trks, to_del, axis=0)
        
        # Associate detections to predicted tracker positions
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            dets, trks, self.iou_threshold
        )
        
        # Update matched trackers with corresponding detections
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :], class_ids[m[0]], scores[m[0]])
            
        # Create and initialize new trackers for unmatched detections
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i, :], class_ids[i], scores[i])
            self.trackers.append(trk)
            
        # Iterate over trackers to construct active tracker list to return
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id, trk.class_id, trk.score])).reshape(1, 7))
            i -= 1
            # Remove dead trackers
            if trk.time_since_update > self.max_age:
                self.trackers.remove(trk)
                
        if len(ret) > 0:
            return np.concatenate(ret, axis=0)
        return np.empty((0, 7))
