from scipy.optimize import linear_sum_assignment
import numpy as np

def calculate_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    box1Area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2Area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return interArea / float(box1Area + box2Area - interArea + 1e-6)

def calculate_centroid(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])

class Track:
    def __init__(self, track_id, bbox, class_id):
        self.id = track_id
        self.bbox = np.array(bbox) # [x1, y1, x2, y2]
        self.class_id = class_id
        self.age = 0
        self.hits = 1
        self.state = "tentative" # tentative, confirmed, lost
        self.velocity = np.array([0.0, 0.0])
        self.last_centroid = calculate_centroid(bbox)

    def predict(self):
        """Predict next position based on velocity."""
        # Simple linear motion prediction
        pred_bbox = self.bbox.copy()
        pred_bbox[0] += self.velocity[0]
        pred_bbox[2] += self.velocity[0]
        pred_bbox[1] += self.velocity[1]
        pred_bbox[3] += self.velocity[1]
        return pred_bbox

    def update(self, bbox, class_id, min_hits):
        curr_centroid = calculate_centroid(bbox)
        # Update velocity: weighted average to smooth noise
        new_v = curr_centroid - self.last_centroid
        self.velocity = 0.7 * self.velocity + 0.3 * new_v
        
        self.bbox = np.array(bbox)
        self.last_centroid = curr_centroid
        self.class_id = class_id
        self.age = 0
        self.hits += 1
        if self.state == "tentative" and self.hits >= min_hits:
            self.state = "confirmed"

class HighwayTracker:
    def __init__(self, max_age=15, iou_threshold=0.3, min_hits=3, strict_class_matching=True, **kwargs):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.min_hits = min_hits
        self.strict_class_matching = strict_class_matching
        self.next_id = 1
        self.tracks = []

    def update(self, bboxes, class_ids):
        # print(f"Update called with {len(bboxes)} bboxes") # DEBUG
        if len(bboxes) == 0:
            for t in self.tracks:
                t.age += 1
            self.tracks = [t for t in self.tracks if t.age <= self.max_age]
            return np.array([])

        detections = []
        for i in range(len(bboxes)):
            detections.append({'bbox': bboxes[i], 'class_id': class_ids[i], 'centroid': calculate_centroid(bboxes[i])})

        num_tracks = len(self.tracks)
        num_dets = len(detections)
        
        if num_tracks == 0:
            # Handle cold start
            for i in range(num_dets):
                new_track = Track(self.next_id, detections[i]['bbox'], detections[i]['class_id'])
                self.next_id += 1
                self.tracks.append(new_track)
            return np.zeros(num_dets, dtype=np.int32)

        # 1. Prediction and Cost Matrix
        cost_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)
        for i, track in enumerate(self.tracks):
            pred_bbox = track.predict()
            pred_centroid = calculate_centroid(pred_bbox)
            
            for j, det in enumerate(detections):
                iou = calculate_iou(pred_bbox, det['bbox'])
                dist = np.linalg.norm(pred_centroid - det['centroid'])
                
                # Aspect Ratio stability check
                det_w = det['bbox'][2] - det['bbox'][0]
                det_h = det['bbox'][3] - det['bbox'][1]
                tr_w = track.bbox[2] - track.bbox[0]
                tr_h = track.bbox[3] - track.bbox[1]
                
                det_ar = det_w / (det_h + 1e-6)
                tr_ar = tr_w / (tr_h + 1e-6)
                ar_diff = abs(det_ar - tr_ar)
                
                # Scale stability check
                det_area = det_w * det_h
                tr_area = tr_w * tr_h
                scale_ratio = det_area / (tr_area + 1e-6)
                
                # Class gating
                if self.strict_class_matching and det['class_id'] != track.class_id:
                    cost = 1.0 # Max cost for different class
                elif scale_ratio > 2.5 or scale_ratio < 0.4:
                    cost = 1.0 # Size inconsistency
                elif iou < self.iou_threshold and dist > 150: # Distance gating
                    cost = 1.0
                else:
                    # Hybrid cost: 1 - IOU
                    cost = 1.0 - iou
                
                cost_matrix[i, j] = cost

        # 2. Hungarian Matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_indices = []
        for r, c in zip(row_ind, col_ind):
            if cost_matrix[r, c] < 0.9: # Threshold for valid match
                matched_indices.append((r, c))

        matched_track_idx = [m[0] for m in matched_indices]
        matched_det_idx = [m[1] for m in matched_indices]

        # 3. Update matches
        for t_idx, d_idx in matched_indices:
            self.tracks[t_idx].update(detections[d_idx]['bbox'], detections[d_idx]['class_id'], self.min_hits)

        # 4. Handle unmatched tracks
        for i, track in enumerate(self.tracks):
            if i not in matched_track_idx:
                track.age += 1

        # 5. Handle unmatched detections (New tracks)
        for i in range(num_dets):
            if i not in matched_det_idx:
                new_track = Track(self.next_id, detections[i]['bbox'], detections[i]['class_id'])
                self.next_id += 1
                self.tracks.append(new_track)

        # 6. Prepare output (Only return IDs for confirmed tracks)
        result_ids = [0] * num_dets
        for t_idx, d_idx in matched_indices:
            track = self.tracks[t_idx]
            if track.state == "confirmed":
                result_ids[d_idx] = track.id
            else:
                result_ids[d_idx] = 0 # Mark as unknown/tentative
        
        # 7. Cleanup old tracks
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]

        return np.array(result_ids)

# Alias for backward compatibility
SimpleIOUTracker = HighwayTracker
