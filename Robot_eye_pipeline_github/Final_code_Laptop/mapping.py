import open3d as o3d
import numpy as np
import cv2

class SemanticDenseMapper:
    def __init__(self, fx=542.5, fy=541.4, cx=325.5, cy=242.5, width=640, height=480, floor_plane='auto', 
                 distance_thresh=0.5, overlap_thresh=0.1, min_obs=5, max_inv=10, 
                 icp_sparse_reach=0.8, icp_dense_reach=0.4,
                 wall_height=6.0, grid_size=0.5, overlap_distance=0.15, merge_distance=0.15, draw_orb_features=True):
        """
        Initialize the Semantic Dense Mapper.
        
        Args:
            fx, fy: Camera focal length in x and y directions (pixels)
            cx, cy: Principal point coordinates (pixels)
            width, height: Image resolution in pixels
            floor_plane: Floor plane estimation method ('auto' or numeric value)
            distance_thresh: Maximum distance for object matching (meters)
            overlap_thresh: Minimum overlap ratio for object association
            min_obs: Minimum observations required to display an object
            max_inv: Maximum frames an object can be invisible before removal
            icp_sparse_reach: ICP reach parameter for sparse features
            icp_dense_reach: ICP reach parameter for dense point clouds
            wall_height: Assumed wall height for room visualization (meters)
            grid_size: Grid spacing for room layout visualization (meters)
            overlap_distance: Distance threshold for overlap computation (meters)
            merge_distance: Distance threshold for point cloud merging (meters)
            draw_orb_features: Whether to visualize ORB-SLAM features
        """
        self.wall_height = wall_height
        self.grid_size = grid_size
        self.overlap_distance = overlap_distance
        self.merge_distance = merge_distance
        self.draw_orb_features = draw_orb_features

        # Camera intrinsic matrix from calibration parameters
        self.intrinsics = o3d.camera.PinholeCameraIntrinsic(
            width, height, fx, fy, cx, cy
        )
        
        self.floor_plane = floor_plane
        self.global_sparse_map = o3d.geometry.PointCloud()  # ORB-SLAM sparse keypoint cloud
        self.instances = []  # Detected semantic objects
        self.camera_poses = []  # Camera trajectory from SLAM
        
        # Object association and tracking parameters
        self.DISTANCE_THRESHOLD = distance_thresh
        self.OVERLAP_THRESHOLD = overlap_thresh
        self.DRIFT_DAMPING_FACTOR = 0.9
        self.MAX_FRAMES_INVISIBLE = max_inv
        self.MIN_OBSERVATIONS = min_obs
        self.icp_sparse_reach = icp_sparse_reach
        self.icp_dense_reach = icp_dense_reach
        
        self.class_colors = {
            0: [1.0, 1.0, 0.0],    # Person = Yellow
            2: [0.75, 0.75, 0.75], # Car = Silver
            56: [0.0, 0.5, 1.0],   # Chair = Blue
            57: [1.0, 0.0, 0.0],   # Couch = Red
            59: [0.5, 0.0, 0.5],   # Bed = Purple
            60: [0.0, 0.8, 0.0],   # Dining Table = Green 
            62: [1.0, 0.5, 0.0],   # TV = Orange
            63: [0.0, 1.0, 1.0],   # Laptop = Cyan
            73: [0.6, 0.3, 0.0]    # Bookcase = Brown
        }
        self.class_names = {
            0: "Person", 2: "Car", 56: "Chair", 57: "Couch", 
            59: "Bed", 60: "Dining Table", 62: "TV", 63: "Laptop", 73: "Bookcase"
        }
        
        self.color_names = {
            (1.0, 1.0, 0.0): "Yellow", (0.75, 0.75, 0.75): "Silver", (0.0, 0.5, 1.0): "Blue",
            (1.0, 0.0, 0.0): "Red", (0.5, 0.0, 0.5): "Purple", (0.0, 0.8, 0.0): "Green",
            (1.0, 0.5, 0.0): "Orange", (0.0, 1.0, 1.0): "Cyan", (0.6, 0.3, 0.0): "Brown"
        }


    def _compute_overlap_ratio(self, pcd1, pcd2, overlap_distance):
        """
        Compute bidirectional overlap ratio between two point clouds.
        
        Args:
            pcd1: First point cloud (Open3D PointCloud)
            pcd2: Second point cloud (Open3D PointCloud)
            overlap_distance: Distance threshold for neighborhood search (meters)
        
        Returns:
            Tuple of (ratio_1, ratio_2) where:
            - ratio_1: fraction of pcd1 points within overlap_distance of pcd2
            - ratio_2: fraction of pcd2 points within overlap_distance of pcd1
        """
        if len(pcd1.points) == 0 or len(pcd2.points) == 0:
            return 0.0, 0.0
        
        pcd2_tree = o3d.geometry.KDTreeFlann(pcd2)
        pcd1_tree = o3d.geometry.KDTreeFlann(pcd1)
        
        # Count points in pcd1 that have neighbors in pcd2
        overlap_count_1 = sum(1 for i in range(len(pcd1.points)) if pcd2_tree.search_radius_vector_3d(pcd1.points[i], overlap_distance)[0] > 0)
        # Count points in pcd2 that have neighbors in pcd1
        overlap_count_2 = sum(1 for i in range(len(pcd2.points)) if pcd1_tree.search_radius_vector_3d(pcd2.points[i], overlap_distance)[0] > 0)
        
        return overlap_count_1 / len(pcd1.points), overlap_count_2 / len(pcd2.points)

    def _compute_matching_score(self, instance, new_pcd, new_center, confidence, dist_thresh):
        """
        Compute matching score between a new observation and an existing instance.
        
        Combines spatial proximity, point cloud overlap, and YOLO confidence to
        determine if the new observation belongs to an existing object.
        
        Args:
            instance: Existing tracked object dictionary
            new_pcd: New point cloud observation (Open3D PointCloud)
            new_center: Center of new observation (numpy array)
            confidence: YOLO detection confidence score [0, 1]
            dist_thresh: Distance threshold for spatial proximity (meters)
        
        Returns:
            Tuple of (score, overlap) where:
            - score: Combined matching score (higher = better match)
            - overlap: Mean bidirectional overlap ratio
        """
        distance = np.linalg.norm(instance['center'] - new_center)
        overlap_ratio_new, overlap_ratio_old = self._compute_overlap_ratio(new_pcd, instance['pcd'], overlap_distance=self.overlap_distance)
        mean_overlap = (overlap_ratio_new + overlap_ratio_old) / 2.0
        
        # Spatial component: penalizes distance based on threshold
        distance_score = max(0, 1.0 - (distance / dist_thresh))
        # Overlap component: rewards point cloud overlap
        overlap_score = mean_overlap * 2.0
        # Confidence component: rewards high YOLO detection confidence
        confidence_score = confidence * 0.5
        
        return distance_score + overlap_score + confidence_score, mean_overlap

    def _mark_frame_invisible(self):
        """
        Track invisible frames for each instance and remove objects that haven't
        been observed for too many consecutive frames.
        
        Objects marked as invisible have their invisible frame counter incremented.
        When MAX_FRAMES_INVISIBLE is exceeded, the object is removed from tracking.
        """
        for instance in self.instances[:]:
            if not instance.get('visible', True):
                # Increment invisible frame counter
                instance['frames_invisible'] = instance.get('frames_invisible', 0) + 1
                # Remove object if it's been invisible too long
                if instance['frames_invisible'] > self.MAX_FRAMES_INVISIBLE:
                    print(
                        f"[REMOVED] {instance['class_name']} "
                        f"after {instance['frames_invisible']} invisible frames"
                    )
                    self.instances.remove(instance)

    def _create_axis_label(self, letter, position, color=[1.0, 1.0, 1.0], scale=0.1):
        """
        Create a 3D line-based label for axis visualization (X, Y, or Z).
        
        Args:
            letter: Label character ('X', 'Y', or 'Z')
            position: 3D position for label placement (numpy array)
            color: RGB color [0-1] (default: white)
            scale: Size of label geometry (default: 0.1 meters)
        
        Returns:
            Open3D LineSet object representing the axis label, or None if invalid letter
        """
        points, lines = [], []
        if letter == 'X':
            points = [position + np.array([-scale, -scale, 0.0]), position + np.array([scale, scale, 0.0]),
                      position + np.array([-scale, scale, 0.0]), position + np.array([scale, -scale, 0.0])]
            lines = [[0, 1], [2, 3]]
        elif letter == 'Y':
            points = [position + np.array([0.0, -scale, 0.0]), position + np.array([0.0, 0.0, 0.0]),
                      position + np.array([-scale, scale, 0.0]), position + np.array([scale, scale, 0.0])]
            lines = [[0, 1], [1, 2], [1, 3]]
        elif letter == 'Z':
            points = [position + np.array([-scale, scale, 0.0]), position + np.array([scale, scale, 0.0]),
                      position + np.array([-scale, -scale, 0.0]), position + np.array([scale, -scale, 0.0])]
            lines = [[0, 1], [1, 3], [3, 2]]
        else:
            return None

        label = o3d.geometry.LineSet()
        label.points = o3d.utility.Vector3dVector(points)
        label.lines = o3d.utility.Vector2iVector(lines)
        label.colors = o3d.utility.Vector3dVector([color for _ in lines])
        return label

    def _create_axis_labels(self, axis_size=0.5, offset=0.15):
        """
        Create a set of X, Y, Z axis labels for coordinate frame visualization.
        
        Args:
            axis_size: Length of each axis line (meters, default: 0.5)
            offset: Offset from origin for label placement (meters, default: 0.15)
        
        Returns:
            List of three Open3D LineSet objects (X in red, Y in green, Z in blue)
        """
        labels = [
            self._create_axis_label('X', np.array([axis_size + offset, 0.0, 0.0]), color=[1.0, 0.0, 0.0]),
            self._create_axis_label('Y', np.array([0.0, axis_size + offset, 0.0]), color=[0.0, 1.0, 0.0]),
            self._create_axis_label('Z', np.array([0.0, 0.0, axis_size + offset]), color=[0.0, 0.0, 1.0])
        ]
        return [l for l in labels if l is not None]

    def _world_to_room_coordinates(self, point):
        """
        Converts a point from the ORB-SLAM/world coordinate frame to the
        room-corner coordinate frame. The room origin is the selected wall
        corner, X and Y are aligned with the two walls, and Z is measured
        upward from the floor at that corner.
        """
        if not hasattr(self, 'reference_corner') or not hasattr(self, 'room_dir_x') or not hasattr(self, 'room_dir_y'):
            raise RuntimeError("Room coordinate frame is not available yet. Call _extract_and_draw_room first.")

        point = np.asarray(point, dtype=float)
        shifted_xy = np.array([
            point[0] - self.reference_corner[0],
            point[1] - self.reference_corner[1]
        ])

        rel_x = float(np.dot(shifted_xy, self.room_dir_x))
        rel_y = float(np.dot(shifted_xy, self.room_dir_y))
        rel_z = float(point[2] - self.reference_corner[2])

        return np.array([rel_x, rel_y, rel_z])

    def _get_slam_to_room_transform(self):
        """
        Returns a 4x4 homogeneous transformation matrix that maps points from
        the ORB-SLAM/world frame to the room-corner frame:

            p_room = T_room_from_slam @ p_slam
        """
        if not hasattr(self, 'reference_corner') or not hasattr(self, 'R_3x3'):
            raise RuntimeError("Room coordinate frame is not available yet. Call _extract_and_draw_room first.")

        T_room_from_slam = np.eye(4)
        T_room_from_slam[:3, :3] = self.R_3x3.T
        T_room_from_slam[:3, 3] = -self.R_3x3.T @ self.reference_corner
        return T_room_from_slam

    def _print_room_frame_summary(self, valid_instances):
        """
        Prints the transformation matrix and the object centers expressed in
        the room-corner coordinate frame.
        """
        if not hasattr(self, 'reference_corner') or not hasattr(self, 'R_3x3'):
            print("[WARNING] Room coordinate frame was not created, so object coordinates cannot be transformed.")
            return

        T_room_from_slam = self._get_slam_to_room_transform()

        print("\n=== TRANSFORMATION MATRIX: SLAM/WORLD -> ROOM-CORNER FRAME ===")
        print("This maps homogeneous points [X_slam, Y_slam, Z_slam, 1]^T to [X_room, Y_room, Z_room, 1]^T.")
        print(np.round(T_room_from_slam, 3))
        print(
            f"Room-frame origin in SLAM/world coordinates: "
            f"X={self.reference_corner[0]:.3f}, "
            f"Y={self.reference_corner[1]:.3f}, "
            f"Z={self.reference_corner[2]:.3f}"
        )

        print("\n=== DETECTED OBJECTS IN ROOM-CORNER FRAME ===")
        if len(valid_instances) == 0:
            print("No valid object instances passed the observation and point-count filters.")
            return

        for instance in valid_instances:
            room_center = self._world_to_room_coordinates(instance['center'])
            print(
                f"[{instance['class_name']}] "
                f"X={room_center[0]:.2f} m, "
                f"Y={room_center[1]:.2f} m, "
                f"Z={room_center[2]:.2f} m, "
                f"observations={instance.get('total_observations', 0)}, "
                f"points={len(instance['pcd'].points)}"
            )

    def process_frame(self, rgb_np, depth_np, pose_matrix, semantic_objects, sparse_points):
        """
        Processes a single KeyFrame, creating isolated 3D point clouds for each individual mask
        to guarantee background feature contamination is impossible.
        """
        for instance in self.instances:
            instance['visible'] = False
        
        # Reconstruct the rigid ORB-SLAM Sparse Skeleton for this frame
        frame_sparse_pcd = o3d.geometry.PointCloud()
        if sparse_points is not None and len(sparse_points) > 0:
            pts_3d = []
            cx, cy = self.intrinsics.intrinsic_matrix[0, 2], self.intrinsics.intrinsic_matrix[1, 2]
            fx, fy = self.intrinsics.intrinsic_matrix[0, 0], self.intrinsics.intrinsic_matrix[1, 1]
            for (u, v, z) in sparse_points:
                pts_3d.append([(u - cx) * z / fx, (v - cy) * z / fy, z])
            
            frame_sparse_pcd.points = o3d.utility.Vector3dVector(pts_3d)
            frame_sparse_pcd.transform(pose_matrix)
            frame_sparse_pcd.paint_uniform_color([0, 0, 0])

            if len(frame_sparse_pcd.points) > 20:
                frame_sparse_pcd, _ = frame_sparse_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        self.camera_poses.append(pose_matrix)

        # --- INSTANCE-LEVEL SEPARATION LOOP ---
        for obj in semantic_objects:
            class_id = obj['class_id']
            mask = obj['binary_mask']
            confidence = obj.get('confidence', 0.9)
            
            # 1. Create a blank canvas and isolate ONLY this specific object's class color
            semantic_canvas = np.zeros_like(rgb_np)
            color = self.class_colors.get(class_id, [1.0, 1.0, 1.0])
            semantic_canvas[mask > 0] = [color[2]*255, color[1]*255, color[0]*255]

            # 2. Hard-mask the depth map so all pixels outside this specific object become 0
            obj_depth = depth_np.copy()
            obj_depth[mask == 0] = 0
            
            # Skip if the mask contains no valid depth estimates
            if np.sum(obj_depth > 0) < 30:
                continue

            # 3. Build an Open3D RGBD Image strictly for this single instance
            color_img = o3d.geometry.Image(cv2.cvtColor(semantic_canvas, cv2.COLOR_BGR2RGB))
            depth_img = o3d.geometry.Image(obj_depth.astype(np.uint16))

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_img, depth_img, depth_scale=1000.0, depth_trunc=20.0, convert_rgb_to_intensity=False
            )
            
            # 4. Generate the isolated point cloud and transform to global world coordinates
            object_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, self.intrinsics)
            if len(object_pcd.points) == 0:
                continue
                
            object_pcd.transform(pose_matrix)
            
            # 5. Run outlier removal on just this item to shave off fuzzy edge pixels
            object_pcd = object_pcd.select_by_index(object_pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[1])
            if len(object_pcd.points) == 0:
                continue

            # 6. Find which black skeleton points sit inside this clean, isolated object space
            indices = []
            if len(frame_sparse_pcd.points) > 0:
                bbox = object_pcd.get_axis_aligned_bounding_box()
                indices = bbox.get_point_indices_within_bounding_box(frame_sparse_pcd.points)

                if len(indices) > 0:
                    np_colors = np.asarray(frame_sparse_pcd.colors)
                    np_colors[indices] = [1.0, 0.0, 0.0]  # Paint matched points Red

            # Only process objects that have sufficient ORB-SLAM keypoints
            # This ensures objects are grounded in SLAM trajectory
            MIN_ORB_FEATURES = 4
            if len(indices) < MIN_ORB_FEATURES:
                class_name = self.class_names.get(class_id, f"Class {class_id}")
                print(f"[SKIP] {class_name}: Only {len(indices)} ORB features (minimum {MIN_ORB_FEATURES})")
                continue  
            
            # Calculate the center of the detected object
            bbox = object_pcd.get_axis_aligned_bounding_box()
            new_center = bbox.get_center()

            # Large objects (vehicles, furniture) require relaxed thresholds
            # due to viewpoint-dependent center shifts
            is_large_object = (class_id in [2, 57, 59])  # Car, Couch, Bed
            
            # Set matching thresholds based on object category
            dist_thresh = 3.5 if is_large_object else self.DISTANCE_THRESHOLD
            merge_thresh = 2.5 if is_large_object else self.merge_distance
            dup_thresh = 2.0 if is_large_object else 0.25
            voxel_res = 0.05 if is_large_object else 0.02

            best_match, best_score = None, 0.0
            
            # Try to match new observation with existing tracked objects
            for instance in self.instances:
                if instance.get('frames_invisible', 0) > self.MAX_FRAMES_INVISIBLE:
                    continue
                
                is_existing_large = instance['class_id'] in [2, 57, 59]
                dist_thresh = 1.5 if is_existing_large else 0.5
                
                score, overlap = self._compute_matching_score(instance, object_pcd, new_center, confidence, dist_thresh)
                distance = np.linalg.norm(instance['center'] - new_center)

                # Match if spatially close OR have significant point overlap
                if distance > dist_thresh and overlap < self.OVERLAP_THRESHOLD:
                    continue
                
                if (distance < dist_thresh or overlap >= self.OVERLAP_THRESHOLD) and score > best_score:
                    best_match, best_score = instance, score
            
            # Either spawn a new object or update existing one
            if best_match is None:
                # Create new tracked instance
                class_name = self.class_names.get(class_id, f"Class {class_id}")
                self.instances.append({
                    'class_id': class_id, 'class_name': class_name, 'class_votes': {class_id: 1},
                    'total_observations': 1, 'pcd': object_pcd, 'center': new_center,
                    'visible': True, 'frames_invisible': 0, 'confidence': confidence,
                    'certainty_rate': 1.0, 'last_seen_frame': len(self.camera_poses) - 1
                })
                print(f"[NEW] {class_name} at ({new_center[0]:.2f}, {new_center[1]:.2f}, {new_center[2]:.2f})")
            
            else:
                # Update existing instance with new observation
                # Vote-based class refinement helps correct YOLO misclassifications
                best_match['class_votes'][class_id] = best_match['class_votes'].get(class_id, 0) + 1
                best_match['total_observations'] += 1
                winning_class_id = max(best_match['class_votes'], key=best_match['class_votes'].get)
                
                # Update class if consensus has shifted
                if best_match['class_id'] != winning_class_id:
                    print(f"[CLASS UPDATE] {best_match['class_name']} -> {self.class_names.get(winning_class_id)}")
                    best_match['class_id'] = winning_class_id
                    best_match['class_name'] = self.class_names.get(winning_class_id, f"Class {winning_class_id}")
                
                best_match['certainty_rate'] = best_match['class_votes'][winning_class_id] / best_match['total_observations']
                
                # Reject points if classification conflicts with consensus
                if class_id != winning_class_id:
                    incoming_class_name = self.class_names.get(class_id, f"Class {class_id}")
                    print(f"[SKIP] {incoming_class_name} points (classified as {best_match['class_name']})")
                    continue

                # Merge new points into existing object if spatial alignment is good
                dist = np.linalg.norm(best_match['center'] - new_center)
                is_large = best_match['class_id'] in [2, 57, 59]
                
                merge_thresh = 1.2 if is_large else 0.10  # Max drift before rejecting frame
                max_points = 15000 if is_large else 5000  # Memory cap per object
                voxel_res = 0.05 if is_large else 0.02    # Downsampling resolution
                
                # Merge points if drift is acceptable and point budget available
                if dist < merge_thresh:  
                    if len(best_match['pcd'].points) < max_points:
                        # Fine-tune alignment between frames
                        if len(best_match['pcd'].points) > 50:
                            reg = o3d.pipelines.registration.registration_icp(
                                object_pcd, best_match['pcd'], max_correspondence_distance=0.1,
                                estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
                                criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20)
                            )
                            object_pcd.transform(reg.transformation)

                        # Merge point clouds and compress
                        best_match['pcd'] += object_pcd
                        best_match['pcd'] = best_match['pcd'].voxel_down_sample(voxel_size=voxel_res)
                        
                        # Clean and cluster to remove floating artifacts
                        if len(best_match['pcd'].points) > 50:
                            best_match['pcd'], _ = best_match['pcd'].remove_statistical_outlier(nb_neighbors=20, std_ratio=1.5)
                            
                            # DBSCAN clustering keeps only the main object body
                            labels = np.array(best_match['pcd'].cluster_dbscan(eps=0.15, min_points=10, print_progress=False))
                            if len(labels) > 0 and labels.max() >= 0:
                                largest_cluster_idx = np.bincount(labels[labels >= 0]).argmax()
                                valid_indices = np.where(labels == largest_cluster_idx)[0]
                                best_match['pcd'] = best_match['pcd'].select_by_index(valid_indices)
                        
                        bbox = best_match['pcd'].get_axis_aligned_bounding_box()
                        best_match['center'] = bbox.get_center()
                        print(f"[MERGE] Added points to {best_match['class_name']} ({len(best_match['pcd'].points)} pts).")
                    else:
                        print(f"[TRACKING] {best_match['class_name']} shape is locked! Tracked but not adding points.")
                else:
                    print(f"[MERGE] Ignored stretched frame for {best_match['class_name']} (Drift: {dist:.2f}m).")

                best_match['visible'] = True
                best_match['frames_invisible'] = 0


        if len(frame_sparse_pcd.points) > 0:
            self.global_sparse_map += frame_sparse_pcd

        self._mark_frame_invisible()

    def _extract_and_draw_room(self, floor_z, wall_height=None):
        """
        Calculates the bounding box of the room on the XY plane (Z is gravity).
        Uses Histogram Orthogonal Alignment to perfectly align with the dominant walls,
        ignoring irregular room shapes and flying noise.
        """
        if wall_height is None:
            wall_height = self.wall_height

        if len(self.global_sparse_map.points) < 50:
            return []

        # 1. Clean flying noise globally
        cleaned_map, _ = self.global_sparse_map.remove_statistical_outlier(nb_neighbors=40, std_ratio=1.5)
        pts = np.asarray(cleaned_map.points)
        if len(pts) == 0:
            return []

        pts_2d = pts[:, [0, 1]]

        # 2. Find the optimal rotation angle that aligns the walls to the X/Y axes
        # We do this by maximizing the variance of the point histograms (finding the sharpest walls)
        best_angle = 0
        max_score = -1
        angles = np.deg2rad(np.arange(0, 90, 1))
        
        for angle in angles:
            c, s = np.cos(angle), np.sin(angle)
            rot_mat = np.array([[c, -s], [s, c]])
            rotated_pts = pts_2d.dot(rot_mat)
            
            # Create histograms of the points (using 100 bins for high resolution)
            hist_x, _ = np.histogram(rotated_pts[:,0], bins=100)
            hist_y, _ = np.histogram(rotated_pts[:,1], bins=100)
            
            # Sum of squares promotes tall, sharp peaks (which correspond to straight, aligned walls)
            score = np.sum(hist_x**2) + np.sum(hist_y**2)
            
            if score > max_score:
                max_score = score
                best_angle = angle

        # 3. Rotate the points to the optimal axis-aligned orientation
        c, s = np.cos(best_angle), np.sin(best_angle)
        rot_mat = np.array([[c, -s], [s, c]])
        self.room_rot_mat = rot_mat # Store the rotation matrix for later use in transforming the corners back to world coordinates

        aligned_pts = pts_2d.dot(rot_mat)


        # 4. Use a tight percentile filter to get the initial raw baseline
        p_min, p_max = np.percentile(aligned_pts, [0.45, 99.55], axis=0)
        
        # 5. Define the 4 walls (Raw bounds)
        min_x = p_min[0]
        max_x = p_max[0]
        min_y = p_min[1]
        max_y = p_max[1]

        # Optional wall trimming in meters. Keep these at zero for the general submission pipeline.
        # Positive values shrink the room; negative values expand it.
        trim_green_wall = 0.0
        trim_red_wall = 0.0
        trim_far_x = 0.0
        trim_far_y = 0.0

        max_x -= trim_green_wall
        max_y -= trim_red_wall
        min_x += trim_far_x
        min_y += trim_far_y


        aligned_corners = np.array([
            [min_x, min_y],
            [max_x, min_y],
            [max_x, max_y],
            [min_x, max_y]
        ])
        # 6. Rotate the corners back to the original world orientation
        inv_rot_mat = np.array([[c, s], [-s, c]])
        corners_2d = aligned_corners.dot(inv_rot_mat)

        # ----------------------------------------------------------
        # SET REFERENCE CORNER AND DRAW RED DOT
        # ----------------------------------------------------------
        corner_idx = 2 
        self.reference_corner = np.array([corners_2d[corner_idx][0], corners_2d[corner_idx][1], floor_z])
        
        room_geometries = [] 
        
        red_dot = o3d.geometry.TriangleMesh.create_sphere(radius=0.2)
        red_dot.translate(self.reference_corner)
        red_dot.paint_uniform_color([1.0, 0.0, 0.0]) # Pure Red
        room_geometries.append(red_dot)

        # ----------------------------------------------------------
        # MATHEMATICALLY ALIGN 3D AXIS TO THE WALLS (CLEANED)
        # ----------------------------------------------------------
        # Calculate vectors pointing INTO the room along the physical walls
        vec_x = corners_2d[corner_idx ^ 1] - corners_2d[corner_idx]
        vec_y = corners_2d[corner_idx ^ 3] - corners_2d[corner_idx]
        
        # Normalize to get pure directions
        self.room_dir_x = vec_x / np.linalg.norm(vec_x)
        self.room_dir_y = vec_y / np.linalg.norm(vec_y)
        
        corner_axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.5)
        
        # Custom rotation matrix using the physical wall lines!
        # (Saved as self.R_3x3 so we can print it later)
        self.R_3x3 = np.array([
            [self.room_dir_x[0], self.room_dir_y[0], 0.0],
            [self.room_dir_x[1], self.room_dir_y[1], 0.0],
            [0.0,                0.0,                1.0]
        ])
        
        corner_axis.rotate(self.R_3x3, center=(0, 0, 0))
        corner_axis.translate(self.reference_corner)
        room_geometries.append(corner_axis)

        # ----------------------------------------------------------
        # ROOM DIMENSIONS AND WALL LOCATIONS
        # ----------------------------------------------------------
        print("\n[ROOM LAYOUT]")
        print(f"Floor height (Z): {floor_z:.2f} m")
        print(f"Ceiling height (Z): {floor_z + wall_height:.2f} m")

        for i in range(4):
            start = corners_2d[i]
            end = corners_2d[(i + 1) % 4]

            length = np.linalg.norm(end - start)

            print(
                f"Wall {i+1}: "
                f"({start[0]:.2f}, {start[1]:.2f}) -> "
                f"({end[0]:.2f}, {end[1]:.2f}) | "
                f"Length = {length:.2f} m"
            )

        print("\nRoom corners:")
        for i, corner in enumerate(corners_2d):
            print(
                f"Corner {i+1}: "
                f"X={corner[0]:.2f}, "
                f"Y={corner[1]:.2f}, "
                f"Z={floor_z:.2f}"
            )

        pt_A, pt_B, pt_C, pt_D = corners_2d[0], corners_2d[1], corners_2d[2], corners_2d[3]

        vec1 = pt_B - pt_A
        len1 = np.linalg.norm(vec1)
        dir1 = vec1 / len1 if len1 > 0 else np.array([1.0, 0.0])

        vec2 = pt_D - pt_A
        len2 = np.linalg.norm(vec2)
        dir2 = vec2 / len2 if len2 > 0 else np.array([0.0, 1.0])



        # ----------------------------------------------------------
        # FLOOR GRID
        # ----------------------------------------------------------
        step = self.grid_size
        grid_points = []
        grid_lines = []
        l_idx = 0

        # Lines parallel to vec2
        for d in np.arange(0, len1 + 1e-5, step):
            start = pt_A + dir1 * d
            end = start + vec2

            grid_points.extend([
                [start[0], start[1], floor_z],
                [end[0], end[1], floor_z]
            ])

            grid_lines.append([l_idx, l_idx + 1])
            l_idx += 2

        # Lines parallel to vec1
        for d in np.arange(0, len2 + 1e-5, step):
            start = pt_A + dir2 * d
            end = start + vec1

            grid_points.extend([
                [start[0], start[1], floor_z],
                [end[0], end[1], floor_z]
            ])

            grid_lines.append([l_idx, l_idx + 1])
            l_idx += 2

        floor_grid = o3d.geometry.LineSet()
        floor_grid.points = o3d.utility.Vector3dVector(grid_points)
        floor_grid.lines = o3d.utility.Vector2iVector(grid_lines)
        floor_grid.colors = o3d.utility.Vector3dVector(
            [[0.6, 0.6, 0.6] for _ in grid_lines]
        )

        room_geometries.append(floor_grid)

        # ----------------------------------------------------------
        # WALLS
        # ----------------------------------------------------------
        ceil_z = floor_z + wall_height
        wall_step = self.grid_size

        for i in range(4):
            corner_A = corners_2d[i]
            corner_B = corners_2d[(i + 1) % 4]

            wall_points = []
            wall_lines = []
            w_idx = 0

            wall_vec = corner_B - corner_A
            wall_length = np.linalg.norm(wall_vec)

            wall_dir = (
                wall_vec / wall_length
                if wall_length > 0
                else np.array([0.0, 0.0])
            )

            # Horizontal wall lines
            for z_val in np.arange(
                floor_z,
                ceil_z + 1e-5,
                wall_step
            ):
                wall_points.extend([
                    [corner_A[0], corner_A[1], z_val],
                    [corner_B[0], corner_B[1], z_val]
                ])

                wall_lines.append([w_idx, w_idx + 1])
                w_idx += 2

            # Vertical wall lines
            for d in np.arange(
                0,
                wall_length + 1e-5,
                wall_step
            ):
                pt_curr = corner_A + wall_dir * d

                wall_points.extend([
                    [pt_curr[0], pt_curr[1], floor_z],
                    [pt_curr[0], pt_curr[1], ceil_z]
                ])

                wall_lines.append([w_idx, w_idx + 1])
                w_idx += 2

            # Close final edge
            wall_points.extend([
                [corner_B[0], corner_B[1], floor_z],
                [corner_B[0], corner_B[1], ceil_z]
            ])

            wall_lines.append([w_idx, w_idx + 1])

            wall_grid = o3d.geometry.LineSet()
            wall_grid.points = o3d.utility.Vector3dVector(wall_points)
            wall_grid.lines = o3d.utility.Vector2iVector(wall_lines)
            wall_grid.colors = o3d.utility.Vector3dVector(
                [[0.0, 0.8, 0.8] for _ in wall_lines]
            )

            room_geometries.append(wall_grid)

        return room_geometries

    def finalize_and_visualize(self):
        """
        Generate final 3D visualization of detected objects, room layout, and camera trajectory.
        
        Creates a top-down orthographic view showing:
        - All detected semantic objects with axis-aligned bounding boxes
        - Room layout (floor grid and walls) inferred from SLAM sparse map
        - Camera trajectory through the environment
        - ORB-SLAM sparse keypoints (optional)
        
        Displays interactive 3D viewer with mouse controls.
        """
        print("\n>>> SEMANTIC DENSE MAPPING VISUALIZATION <<<")

        if len(self.instances) == 0:
            print("No instances detected!")
            return

        print("\n=== PREPARING DETECTED OBJECTS FOR VISUALIZATION ===")

        display_list = []
        valid_instances = []

        for instance in self.instances:

            # Filter out low-quality detections (few points or observations)
            if len(instance['pcd'].points) < 30 or \
            instance.get('total_observations', 0) < self.MIN_OBSERVATIONS:
                continue

            valid_instances.append(instance)
            pcd = instance['pcd']

            center = instance['center']
            class_name = instance['class_name']
            class_id = instance['class_id']

            certainty = instance.get('certainty_rate', 1.0)

            visibility_status = (
                "VISIBLE"
                if instance.get('visible', False)
                else f"INVISIBLE ({instance.get('frames_invisible', 0)} frames)"
            )

            color = self.class_colors.get(class_id, [1.0, 1.0, 1.0])
            color_name = self.color_names.get(tuple(color), "Unknown")

            # Clean up point clouds for visualization by keeping only main clusters
            if len(pcd.points) > 20:
                # Remove outliers first
                clean_pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=1.2)
                
                # Cluster points and keep only the largest component
                labels = np.array(clean_pcd.cluster_dbscan(eps=0.15, min_points=10, print_progress=False))
                
                if len(labels) > 0 and labels.max() >= 0:
                    # Keep only the main object body (largest cluster)
                    largest_cluster_idx = np.bincount(labels[labels >= 0]).argmax()
                    valid_indices = np.where(labels == largest_cluster_idx)[0]
                    core_pcd = clean_pcd.select_by_index(valid_indices)
                    bbox = core_pcd.get_axis_aligned_bounding_box()
                    pcd = core_pcd
                else:
                    bbox = clean_pcd.get_axis_aligned_bounding_box()
                    pcd = clean_pcd
            else:
                bbox = pcd.get_axis_aligned_bounding_box()
            
            bbox.color = color

            display_list.extend([pcd, bbox])

        if len(display_list) == 0:
            print("No valid instances to display.")
            return
        
        # Estimate floor height from camera trajectory
        camera_positions = np.array([pose[:3, 3] for pose in self.camera_poses])

        axis_idx = 2
        avg_camera_height = float(camera_positions[:, axis_idx].mean())

        floor_position = avg_camera_height - 1.2

        print(f"[FLOOR] Detected at Z = {floor_position:.3f} m")
        print("[LAYOUT] Computing room boundaries from SLAM map...")
        room_geometries = self._extract_and_draw_room(
            floor_z=floor_position,
            wall_height=self.wall_height
        )
        display_list.extend(room_geometries)

        # Optionally include ORB-SLAM sparse skeleton
        if self.draw_orb_features and len(self.global_sparse_map.points) > 0:
            skele = (
                self.global_sparse_map
                .remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)[0]
                .voxel_down_sample(voxel_size=0.02)
            )
            display_list.append(skele)

        # Visualize camera trajectory
        if len(self.camera_poses) > 1:
            camera_positions = np.array([pose[:3, 3] for pose in self.camera_poses])
            lines = [[i, i + 1] for i in range(len(camera_positions) - 1)]

            # Draw camera path as connected line
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(camera_positions)
            line_set.lines = o3d.utility.Vector2iVector(lines)
            line_set.colors = o3d.utility.Vector3dVector([[0, 0, 0] for _ in lines])
            display_list.append(line_set)

            # Draw camera position markers
            for pose in self.camera_poses:
                box = o3d.geometry.TriangleMesh.create_box(width=0.1, height=0.1, depth=0.1)
                box.transform(pose)
                box.paint_uniform_color([0, 0, 1])
                display_list.append(box)

        # Print object locations in room coordinate frame
        self._print_room_frame_summary(valid_instances)

        # Launch interactive 3D visualization
        print("\nLaunching 3D viewer...")
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="Semantic Dense Mapping - Top-Down View", width=1920, height=1080)
        
        for geom in display_list:
            vis.add_geometry(geom)
        
        # Configure rendering
        opt = vis.get_render_option()
        opt.background_color = np.asarray([1.0, 1.0, 1.0])
        
        # Set orthographic top-down view
        ctr = vis.get_view_control()
        ctr.set_front([0.0, 0.0, 1.0])  # Look down
        ctr.set_up([0.0, 1.0, 0.0])     # Up direction
        ctr.change_field_of_view(step=-90)  # Eliminate perspective distortion 
        
        vis.run()
        vis.destroy_window()