import os
import numpy as np
import pandas as pd
import pickle
import gzip
import json
import cv2
from PIL import Image
import shutil
from pathlib import Path
import pandaset
from pandaset.geometry import lidar_points_to_ego, projection, center_box_to_corners
from scipy.spatial.transform import Rotation as R
import transforms3d as t3d
import argparse
import math

class PandaSetToKittiConverter:
    def __init__(self, pandaset_root, output_root, encode_img=False):
        """
        PandaSet到KITTI格式转换器
        
        Args:
            pandaset_root: PandaSet数据集根目录
            output_root: 输出KITTI格式数据集目录
            encode_img: 是否将图像编码为二进制文件 (True: 编码为.bin文件, False: 保存为.png文件)
        """
        self.pandaset_root = pandaset_root
        self.output_root = output_root
        self.encode_img = encode_img
        self.dataset = pandaset.DataSet(pandaset_root)
        
        # 尝试导入yaml
        try:
            import yaml
            self.yaml_available = True
        except ImportError:
            print("Warning: PyYAML not installed. Install with: pip install PyYAML")
            self.yaml_available = False
        
        # KITTI类别映射 (PandaSet -> KITTI)
        self.class_mapping = {
            'Car': 'Car',
            'Pickup Truck': 'Truck',
            'Medium-sized Truck': 'Truck',
            'Semi-truck': 'Truck',
            'Towed Object': 'DontCare',  
            'Motorcycle': 'Cyclist',
            'Other Vehicle - Construction Vehicle': 'Misc',
            'Other Vehicle - Uncommon': 'Misc',
            'Other Vehicle - Pedicab': 'Misc',
            'Emergency Vehicle': 'DontCare',  
            'Bus': 'Tram',  
            'Personal Mobility Device': 'Cyclist', 
            'Motorized Scooter': 'Cyclist',  
            'Bicycle': 'Cyclist',
            'Train': 'Tram',
            'Trolley': 'Tram',
            'Tram / Subway': 'Tram',
            'Pedestrian': 'Pedestrian',
            'Pedestrian with Object': 'Pedestrian',
            'Animals - Other': 'DontCare', 
            'Animals - Bird':'DontCare',
            'Pylons':'DontCare',
            'Road Barriers':'DontCare',
            'Signs': 'DontCare',
            'Cones': 'DontCare',
            'Construction Signs': 'DontCare',
            'Temporary Construction Barriers':'DontCare',
            'Rolling Containers': 'DontCare',
            'Other': 'DontCare',
        }
        
    def encode_image(self, img, flag=True):
        """
        编码图像为二进制格式
        
        Args:
            img: 输入图像
            flag: True for camera (jpg), False for depth image (png)
        
        Returns:
            img_encode: 编码后的二进制数据
        """
        if flag:
            img_encode = cv2.imencode(".jpg", img)[1]
        else:
            img_encode = cv2.imencode(".png", img)[1]
        return img_encode
        
    def create_convert_directories(self):
        """创建KITTI格式目录结构"""
        # dirs = [
        #     'training/image_2',      # 左相机图像
        #     'training/velodyne',     # 点云数据
        #     'training/label_2',      # 2D标签
        #     'training/calib',        # 标定文件
        #     'testing/image_2',
        #     'testing/velodyne', 
        #     'testing/calib',
        #     'val/image_2',
        #     'val/velodyne',
        #     'val/calib',
        #     'val/label_2'
        # ]
        dirs =[
            'velodyne',          # 点云数据
            'image_2',          # 相机图像
            'calib',            # 标定文件
            'label_2',          # 2D标签
        ]
        
        for dir_path in dirs:
            os.makedirs(os.path.join(self.output_root, dir_path), exist_ok=True)
        
    def create_kitti_directories(self):
        """创建KITTI格式目录结构"""
        dirs = [
            'pandaset-kitti/training/image_2',      # 左相机图像
            'pandaset-kitti/training/velodyne',     # 点云数据
            'pandaset-kitti/training/label_2',      # 2D标签
            'pandaset-kitti/training/calib',        # 标定文件
            'pandaset-kitti/testing/image_2',
            'pandaset-kitti/testing/velodyne', 
            'pandaset-kitti/testing/calib',
            'pandaset-kitti/testing/label_2',
            'pandaset-kitti/val/image_2',
            'pandaset-kitti/val/velodyne',
            'pandaset-kitti/val/calib',
            'pandaset-kitti/val/label_2'
        ]

        
        for dir_path in dirs:
            os.makedirs(os.path.join(self.output_root, dir_path), exist_ok=True)            
    
    def pose_to_transform_matrix(self, pose):
        """位姿转换为4x4变换矩阵，传感器局部坐标系 → ego坐标系的变换矩阵"""
        quat = np.array([pose['heading']["w"], pose['heading']["x"], pose['heading']["y"], pose['heading']["z"]])
        pos = np.array([pose['position']["x"], pose['position']["y"], pose['position']["z"]])
        transform_matrix = t3d.affines.compose(np.array(pos),
                                            t3d.quaternions.quat2mat(quat),
                                            [1.0, 1.0, 1.0])
        return transform_matrix

    # def ego_to_camera_transform(self, camera_pose, lidar_pose):
    #     """
    #     计算从标准ego坐标系到相机坐标系的变换矩阵
    #     """
    #     # 相机在世界坐标系下的位姿
    #     T_world_to_camera = np.linalg.inv(self.pose_to_transform_matrix(camera_pose))
        
    #     # ego(LiDAR)在世界坐标系下的位姿  
    #     T_world_to_ego = np.linalg.inv(self.pose_to_transform_matrix(lidar_pose))
        
    #     # ego到camera的变换: T_ego_to_camera = T_world_to_camera @ T_ego_to_world
    #     T_ego_to_camera = T_world_to_camera @ np.linalg.inv(T_world_to_ego)
        
    #     return T_ego_to_camera
    
    def normative_ego_to_camera_transform(self, camera_pose, lidar_pose):
        """
        计算从标准ego坐标系到相机坐标系的变换矩阵
        """
        # 相机在世界坐标系下的位姿
        T_world_to_camera = np.linalg.inv(self.pose_to_transform_matrix(camera_pose))
        
        # ego(LiDAR)在世界坐标系下的位姿  
        T_world_to_pandaset_ego = np.linalg.inv(self.pose_to_transform_matrix(lidar_pose))
        
        # PandaSet ego到camera的变换
        T_pandaset_ego_to_camera = T_world_to_camera @ np.linalg.inv(T_world_to_pandaset_ego)

        # Pandaset ego coordinates are:
        # - x pointing to the right
        # - y pointing to the front
        # - z pointing up
        # Normative coordinates are:
        # - x pointing foreward
        # - y pointings to the left
        # - z pointing to the top
        # So a transformation is required to the match the normative coordinates
        
        # PandaSet ego -> 标准 ego的变换
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = np.array([
            [0,  1,  0],  # x_ego = y_pandaset (front)
            [-1, 0,  0],  # y_ego = -x_pandaset (left = -right)
            [0,  0,  1]   # z_ego = z_pandaset (up)
        ])
    
        # normative ego到camera的变换
        T_normative_ego_to_camera = T_pandaset_ego_to_camera @ np.linalg.inv(transform_matrix)

        return T_normative_ego_to_camera

    def world_to_camera_transform(self, camera_pose):
        """
        计算从world坐标系(原始lidar坐标系)到相机坐标系的变换矩阵
        """
        camera_pose_mat = self.pose_to_transform_matrix(camera_pose)

        T_world_to_camera = np.linalg.inv(camera_pose_mat)
        
        return T_world_to_camera
    
    def world_to_normative_ego_transform(self, lidar_pose):
        """
        计算从world坐标系(原始lidar坐标系)到标准ego的变换矩阵
        """
        lidar_pose_mat = self.pose_to_transform_matrix(lidar_pose)

        T_world_to_pandaset_ego = np.linalg.inv(lidar_pose_mat)

        # PandaSet ego -> 标准 ego的变换
        transform_matrix = np.eye(4)
        transform_matrix[:3, :3] = np.array([
            [0,  1,  0],  # x_ego = y_pandaset (front)
            [-1, 0,  0],  # y_ego = -x_pandaset (left = -right)
            [0,  0,  1]   # z_ego = z_pandaset (up)
        ])

        T_world_to_ego = transform_matrix @ T_world_to_pandaset_ego

        return T_world_to_ego
    
    def pandaset_ego_to_normative_ego(self, points_pandaset):
        """
        将PandaSet ego坐标系转换为标准ego坐标系
        
        PandaSet ego: x=right, y=front, z=up
        标准 ego:    x=front, y=left,  z=up
        
        Args:
            points_pandaset: PandaSet ego坐标系下的点，shape为(N, 3)
        
        Returns:
            points: 标准 ego坐标系下的点，shape为(N, 3)
        """
        transform_matrix = np.array([
            [0,  1,  0],  # x_kitti = y_pandaset
            [-1, 0,  0],  # y_kitti = -x_pandaset
            [0,  0,  1]   # z_kitti = z_pandaset
        ])

        points = (transform_matrix @ points_pandaset.T).T
        return points

    def convert_sequence(self, seq_id, initial_frame_id):
        """转换单个序列"""
        print(f"Converting sequence {seq_id}...")
        
        seq = self.dataset[seq_id]
        seq.load()

        # 选择pandar64 (sensor_id=1) - Forward-Facing LiDAR
        seq.lidar.set_sensor(1)
        
        # 获取帧数
        num_frames = len(seq.lidar.timestamps)
        
        print(f"Found {num_frames} frames in sequence {seq_id}")
        
        for frame_idx in range(num_frames):
            # 生成全局帧ID
            # global_frame_id = f"{int(seq_id):03d}_{frame_idx:06d}"
            ## generate global_frame_id with format {:06d}
            global_frame_id = f"{initial_frame_id + frame_idx:06d}"
            try:
                # 1. 转换点云数据
                self.convert_lidar_data(seq, frame_idx, global_frame_id)
                
                # 2. 转换相机图像
                self.convert_camera_data(seq_id, frame_idx, global_frame_id)
                
                # 3. 生成标定文件
                self.generate_calibration_file(seq, frame_idx, global_frame_id)
                
                # 4. 转换标注数据

                self.convert_annotations(seq, frame_idx, global_frame_id)
                    
                print(f"  Frame {frame_idx}/{num_frames-1} processed")
                
            except Exception as e:
                print(f"  Error processing frame {frame_idx}: {e}")
                continue
                
    def convert_lidar_data(self, seq, frame_idx, global_frame_id):
        """
        转换LiDAR数据到标准ego坐标系
        """
        try:
            # 获取LiDAR数据 (世界坐标系下)
            lidar_data = seq.lidar[frame_idx]
            lidar_pose = seq.lidar.poses[frame_idx]
            
            # 检查数据是否有效
            if lidar_data is None or len(lidar_data) == 0:
                print(f"    Warning: Empty lidar data for frame {frame_idx}")
                output_path = os.path.join(self.output_root, 'velodyne', f'{global_frame_id}.bin')
                np.array([], dtype=np.float32).tofile(output_path)
                return
            
            # 提取xyz坐标和强度
            points_world = lidar_data[['x', 'y', 'z']].values
            intensity = lidar_data['i'].values if 'i' in lidar_data.columns else np.zeros(len(points_world))
            
            # 使用官方方法转换到ego坐标系
            points_ego = lidar_points_to_ego(points_world, lidar_pose)
            points_normative_ego = self.pandaset_ego_to_normative_ego(points_ego)

            # 组合为KITTI格式 [x, y, z, intensity]
            kitti_points = np.hstack([points_normative_ego, intensity.reshape(-1, 1)])

            # 保存为二进制文件
            output_path = os.path.join(self.output_root, 'velodyne', f'{global_frame_id}.bin')
            kitti_points.astype(np.float32).tofile(output_path)
            
            print(f"    Converted {len(points_ego)} points to ego coordinate system")
            
        except Exception as e:
            print(f"    Error converting lidar data for frame {frame_idx}: {e}")
            output_path = os.path.join(self.output_root, 'velodyne', f'{global_frame_id}.bin')
            np.array([], dtype=np.float32).tofile(output_path)
        
    def convert_camera_data(self, seq_id, frame_idx, global_frame_id):
        """转换相机图像"""
        try:
            # 获取front_camera图像路径
            camera_path = os.path.join(self.pandaset_root, seq_id, 'camera', 'front_camera', f'{frame_idx:02d}.jpg')
            
            if not os.path.exists(camera_path):
                print(f"    Warning: Camera image not found: {camera_path}")
                return
                
            if self.encode_img:
                # 编码模式：读取原始图像并编码为二进制文件
                output_path = os.path.join(self.output_root, 'image_2', f'{global_frame_id}.bin')
                
                # 读取原始图像
                img_bgr = cv2.imread(camera_path)
                if img_bgr is None:
                    print(f"    Warning: Could not read image: {camera_path}")
                    return
                
                # 编码为二进制
                encoded_img = self.encode_image(img_bgr, flag=True)
                
                # 保存二进制文件
                with open(output_path, 'wb') as f:
                    f.write(encoded_img.tobytes())
                    
                print(f"    Encoded image to binary: {os.path.basename(output_path)}")
            else:
                # 直接拷贝模式：拷贝原始图像文件
                output_path = os.path.join(self.output_root, 'image_2', f'{global_frame_id}.jpg')
                
                # 直接拷贝文件
                import shutil
                shutil.copy2(camera_path, output_path)
                
                print(f"    Copied image: {os.path.basename(output_path)}")

        except Exception as e:
            print(f"    Error converting camera data for frame {frame_idx}: {e}")
            import traceback
            traceback.print_exc()
            
    def generate_calibration_file(self, seq, frame_idx, global_frame_id):
        """生成KITTI格式标定文件 - ego到camera的变换"""
        try:
            camera_intrinsics = seq.camera['front_camera'].intrinsics
            camera_pose = seq.camera['front_camera'].poses[frame_idx]
            lidar_pose = seq.lidar.poses[frame_idx]
            
            # 获取相机内参和投影矩阵
            fx, fy, cx, cy = camera_intrinsics.fx, camera_intrinsics.fy, camera_intrinsics.cx, camera_intrinsics.cy
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            P2 = np.hstack([K, np.zeros((3, 1))])
            
            # ego到相机的变换矩阵
            T_ego_to_camera = self.normative_ego_to_camera_transform(camera_pose, lidar_pose)
            Tr_velo_to_cam = T_ego_to_camera[:3, :]  # 3x4变换矩阵

            Tr_world_to_ego = self.world_to_normative_ego_transform(lidar_pose)
            Tr_world_to_ego = Tr_world_to_ego[:3, :]  # 3x4变换矩阵
            Tr_world_to_cam = self.world_to_camera_transform(camera_pose)
            Tr_world_to_cam = Tr_world_to_cam[:3, :]  # 3x4变换矩阵
            # R0_rect = np.array([
            # [0, 0, -1],
            # [0, 1, 0],
            # [1, 0, 0]
            # ]) #原始坐标系绕 y 轴顺时针旋转 90 度后的新坐标系
            # 写入标定文件
            calib_path = os.path.join(self.output_root, 'calib', f'{global_frame_id}.txt')
            with open(calib_path, 'w') as f:
                f.write(f"P0: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P1: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P2: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P3: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"R0_rect: {' '.join(map(str, np.eye(3).flatten()))}\n")
                # f.write(f"R0_rect: {' '.join(map(str, R0_rect.flatten()))}\n")
                f.write(f"Tr_velo_to_cam: {' '.join(map(str, Tr_velo_to_cam.flatten()))}\n")
                f.write(f"Tr_imu_to_velo: {' '.join(map(str, np.eye(3, 4).flatten()))}\n")
                f.write(f"Tr_world_to_ego: {' '.join(map(str, Tr_world_to_ego.flatten()))}\n")
                f.write(f"Tr_world_to_cam: {' '.join(map(str, Tr_world_to_cam.flatten()))}\n")
                
        except Exception as e:
            print(f"    Error generating calibration file for frame {frame_idx}: {e}")
            import traceback
            traceback.print_exc()
            
    def convert_annotations(self, seq, frame_idx, global_frame_id):
        """转换3D标注到KITTI格式"""
        try:
            # 加载3D标注
            try:
                cuboids = seq.cuboids[frame_idx]
            except:
                print(f"Unable to load cuboids for frame {frame_idx}, creating empty label file.")
                # 如果无法加载cuboids，创建空标注文件
                label_path = os.path.join(self.output_root, 'training', 'label_2', f'{global_frame_id}.txt')
                open(label_path, 'w').close()
                return
                
            if cuboids is None or len(cuboids) == 0:
                # 创建空标注文件
                print(f"No cuboids found for frame {frame_idx}, creating empty label file.")
                label_path = os.path.join(self.output_root, 'training', 'label_2', f'{global_frame_id}.txt')
                open(label_path, 'w').close()
                return
                
            camera_pose = seq.camera['front_camera'].poses[frame_idx]
            lidar_pose = seq.lidar.poses[frame_idx]
            camera_intrinsics = seq.camera['front_camera'].intrinsics
            
            # 获取相机内参
            fx = camera_intrinsics.fx
            fy = camera_intrinsics.fy
            cx = camera_intrinsics.cx
            cy = camera_intrinsics.cy
            
            # 相机内参矩阵
            K = np.array([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
            
            # world到相机的变换矩阵
            T_world_to_camera = self.world_to_camera_transform(camera_pose)
            
            kitti_labels = []
            
            for _, cuboid in cuboids.iterrows():
                # 映射类别
                pandaset_class = cuboid.get('label', 'Other')
                kitti_class = self.class_mapping.get(pandaset_class, 'DontCare')
                
                # 3D边界框参数（世界坐标系）
                position_world = np.array([cuboid['position.x'], cuboid['position.y'], (cuboid['position.z']- cuboid['dimensions.z'] / 2)])
                dimensions = np.array([cuboid['dimensions.x'], cuboid['dimensions.y'], cuboid['dimensions.z']])
                yaw = cuboid.get('yaw', 0.0)
                
                # 转换到ego坐标系
                ego_center = lidar_points_to_ego(position_world.reshape(1, 3), lidar_pose)[0]

                # Compute the yaw in ego coordinates
                yaxis_points_from_pose = lidar_points_to_ego(np.array([[0, 0, 0], [0, 1., 0]]), lidar_pose)
                yaxis_from_pose = yaxis_points_from_pose[1, :] - yaxis_points_from_pose[0, :]
                
                # rotation angle in rads of the y axis around the z axis
                zrot_world_to_ego = np.arctan2(-yaxis_from_pose[0], yaxis_from_pose[1])
                ego_yaw = yaw + zrot_world_to_ego
                
                # # 标准化到[-π, π]
                # while ego_yaw > np.pi:
                #     ego_yaw -= 2 * np.pi
                # while ego_yaw < -np.pi:
                #     ego_yaw += 2 * np.pi

                # Pandaset ego coordinates are:
                # - x pointing to the right
                # - y pointing to the front
                # - z pointing up
                # Normative coordinates are:
                # - x pointing foreward
                # - y pointings to the left
                # - z pointing to the top
                # So a transformation is required to match the normative coordinates
                
                ego_x = ego_center[1]   # x_normative = y_pandaset (front)
                ego_y = -ego_center[0]  # y_normative = -x_pandaset (left = -right)
                ego_z = ego_center[2]   # z_normative = z_pandaset (up)
                
                ego_dx = dimensions[1]  # length (front-back) -> x dimension in normative
                ego_dy = dimensions[0]  # width (left-right) -> y dimension in normative  
                ego_dz = dimensions[2]  # height (up-down) -> z dimension in normative
                
                # 转换到相机坐标系
                position_world_homo = np.append(position_world, 1)
                position_camera = (T_world_to_camera @ position_world_homo)[:3]

                # 过滤相机后方的物体
                if position_camera[2] <= 0:
                    continue
                    
                # 获取3D边界框角点并投影到图像
                corners_3d_camera = self.get_3d_bbox_corners_camera(
                    position_world, dimensions, yaw, T_world_to_camera
                )
                
                # 投影到图像平面
                bbox_2d = self.project_3d_corners_to_2d(corners_3d_camera, K)
                
                if bbox_2d is None:
                    continue
                    
                # KITTI格式标注
                truncated = 0.0  # 截断度
                occluded = 0     # 遮挡度
                alpha = ego_yaw  # 观察角度

                ego_yaw = -0.5*np.pi - ego_yaw

                # 构造KITTI标注行
                label_line = f"{kitti_class} {truncated:.2f} {occluded} {alpha:.6f} " \
                           f"{bbox_2d[0]:.2f} {bbox_2d[1]:.2f} {bbox_2d[2]:.2f} {bbox_2d[3]:.2f} " \
                           f"{ego_dz} {ego_dy} {ego_dx} {position_camera[0]:.2f} {position_camera[1]:.2f} {position_camera[2]:.2f} {ego_yaw:.2f}"
                
                kitti_labels.append(label_line)
                
            # 保存标注文件
            label_path = os.path.join(self.output_root, 'label_2', f'{global_frame_id}.txt')
            with open(label_path, 'w') as f:
                for label in kitti_labels:
                    f.write(label + '\n')
                
            print(f"    Saved {len(kitti_labels)} annotations")
                
        except Exception as e:
            print(f"    Error converting annotations for frame {frame_idx}: {e}")
            import traceback
            traceback.print_exc()
            # 创建空标注文件
            label_path = os.path.join(self.output_root, 'label_2', f'{global_frame_id}.txt')
            open(label_path, 'w').close()
    
    def get_3d_bbox_corners_camera(self, position_world, dimensions, yaw, T_world_to_camera):
        """
        获取3D边界框在相机坐标系下的8个角点
        
        Args:
            position_world: 世界坐标系下的中心点 (3,)
            dimensions: PandaSet格式尺寸 [width, length, height] (3,)
            yaw: 世界坐标系下的yaw角 (标量)
            T_world_to_camera: 世界到相机的变换矩阵 (4, 4)
        
        Returns:
            corners_camera: 8个角点在相机坐标系下的坐标 (8, 3)
        """
        # 1. 在世界坐标系下生成8个角点
        # 使用官方的center_box_to_corners函数（输入world坐标系参数）
        box_world = [position_world[0], position_world[1], position_world[2],
                     dimensions[0], dimensions[1], dimensions[2], yaw]
        corners_world = center_box_to_corners(box_world)

        # 2. 转换到相机坐标系
        corners_world_homo = np.hstack([corners_world, np.ones((8, 1))])
        corners_camera_homo = (T_world_to_camera @ corners_world_homo.T).T
        corners_camera = corners_camera_homo[:, :3]
        
        return corners_camera

    def project_3d_corners_to_2d(self, corners_3d_camera, K):
        """
        将3D角点投影到图像平面并计算2D边界框
        
        Args:
            corners_3d_camera: 8个角点在相机坐标系下的坐标 (8, 3)
            K: 相机内参矩阵 (3, 3)
        
        Returns:
            bbox_2d: [x1, y1, x2, y2] 或 None
        """
        # 过滤相机后方的点
        valid_corners = corners_3d_camera[corners_3d_camera[:, 2] > 0]
        
        if len(valid_corners) == 0:
            return None
        
        # 投影到图像平面
        points_2d_homo = (K @ valid_corners.T).T
        points_2d = points_2d_homo[:, :2] / points_2d_homo[:, 2:3]
        
        # 计算2D边界框
        x_min, y_min = np.min(points_2d, axis=0)
        x_max, y_max = np.max(points_2d, axis=0)
        
        return [x_min, y_min, x_max, y_max]

    def project_3d_to_2d(self, points3d_camera, K, filter_outliers=True):
        """3D点投影到2D图像"""
        if len(points3d_camera) == 0:
            return None
        
        inliner_indices_arr = np.arange(points3d_camera.shape[1])
        if filter_outliers:
            condition = points3d_camera[2, :] > 0.0
            points3d_camera = points3d_camera[:, condition]
            inliner_indices_arr = inliner_indices_arr[condition]
            
        # 投影到图像平面
        points2d_camera = K @ points3d_camera.T
        points2d_camera = points2d_camera[:2] / points2d_camera[2]

        # if filter_outliers:
        #     image_w, image_h = camera_data.size
        #     condition = np.logical_and(
        #         (points2d_camera[:, 1] < image_h) & (points2d_camera[:, 1] > 0),
        #         (points2d_camera[:, 0] < image_w) & (points2d_camera[:, 0] > 0))
        #     points2d_camera = points2d_camera[condition]
        #     points3d_camera = (points3d_camera.T)[condition]
        #     inliner_indices_arr = inliner_indices_arr[condition]
        
        # 计算2D边界框
        x_min, x_max = points2d_camera[0].min(), points2d_camera[0].max()
        y_min, y_max = points2d_camera[1].min(), points2d_camera[1].max()

        return [x_min, y_min, x_max, y_max]
        
    # def convert_dataset(self, sequences=None, train_ratio=1.0):
    #     """转换整个数据集"""
    #     print("Creating KITTI directory structure...")
    #     self.create_kitti_directories()
        
    #     if sequences is None:
    #         # 自动检测所有序列
    #         sequences = []
    #         for item in os.listdir(self.pandaset_root):
    #             if os.path.isdir(os.path.join(self.pandaset_root, item)) and item.isdigit():
    #                 sequences.append(item)
    #         sequences.sort()
            
    #     print(f"Found {len(sequences)} sequences: {sequences}")
        
    #     # 划分训练集和测试集
    #     split_idx = int(len(sequences) * train_ratio)
    #     train_sequences = sequences[:split_idx]
    #     test_sequences = sequences[split_idx:]
        
    #     print(f"Training sequences: {train_sequences}")
    #     print(f"Testing sequences: {test_sequences}")
    #     initial_frame_id = 0
        
    #     # 转换训练集
    #     for seq_id in train_sequences:
    #         self.convert_sequence(seq_id, initial_frame_id, 'training')
    #         initial_frame_id += len(self.dataset[seq_id].lidar.timestamps)  # 更新初始帧ID
            
    #     # 转换测试集
    #     for seq_id in test_sequences:
    #         self.convert_sequence(seq_id, initial_frame_id,  'testing')
    #         initial_frame_id += len(self.dataset[seq_id].lidar.timestamps)  # 更新初始帧ID
            
    #     print("Conversion completed!")
    #     print(f"Output directory: {self.output_root}")
    #     print("\n重要说明:")
    #     print("1. 转换后的点云数据在ego坐标系下")
    #     print("2. 使用了pandar64 (sensor_id=1) 前向LiDAR数据")
    #     print("3. 使用了front_camera相机数据")
    #     print("4. 标定参数已按KITTI格式生成，包含ego到相机的变换")
    #     print("5. 可以使用KITTI工具进行标定验证")

## convert tho whole dataset
    def convert_dataset(self, sequences=None):
        """转换整个数据集"""
        print("Creating KITTI directory structure...")
        self.create_convert_directories()
        
        if sequences is None:
            # 自动检测所有序列
            sequences = []
            for item in os.listdir(self.pandaset_root):
                if os.path.isdir(os.path.join(self.pandaset_root, item)) and item.isdigit():
                    sequences.append(item)
            sequences.sort()
            
        print(f"Found {len(sequences)} sequences: {sequences}")
        

        print(f"Converting sequences: {sequences}")
        initial_frame_id = 0

        # 转换所有序列
        for seq_id in sequences:
            self.convert_sequence(seq_id, initial_frame_id)
            initial_frame_id += len(self.dataset[seq_id].lidar.timestamps)  # 更新初始帧ID
            
            
        print("Conversion completed!")
        print(f"Output directory: {self.output_root}")
        print("\n重要说明:")
        print("1. 转换后的点云数据在ego坐标系下")
        print("2. 使用了pandar64 (sensor_id=1) 前向LiDAR数据")
        print("3. 使用了front_camera相机数据")
        print("4. 标定参数已按KITTI格式生成，包含ego到相机的变换")
        print("5. 可以使用KITTI工具进行标定验证")
        
    def gen_imagesets(self, train_ratio=0.7, val_ratio=0.2):
        imageSets_dir = os.path.join(self.output_root, 'ImageSets')
        os.makedirs(imageSets_dir, exist_ok=True)
        
        image_files = sorted(os.listdir(os.path.join(self.output_root, 'image_2')))
        total_images = len(image_files)
        test_radio = 1 - train_ratio - val_ratio
        train_size = int(total_images * train_ratio)
        val_size = int(total_images * val_ratio)
        test_size = total_images - train_size - val_size
        
        ## split dataset
        train_files = image_files[:train_size]
        val_files = image_files[train_size:train_size + val_size]
        test_files = image_files[train_size + val_size:]
        
        ## merge train and val
        trainval_files = train_files + val_files
        
        ## write file lists to text files
        with open(os.path.join(imageSets_dir, 'train.txt'), 'w') as f:
            for file_name in train_files:
                f.write(f"{file_name.split('.')[0]}\n")
        with open(os.path.join(imageSets_dir, 'val.txt'), 'w') as f:
            for file_name in val_files:
                f.write(f"{file_name.split('.')[0]}\n")
        with open(os.path.join(imageSets_dir, 'test.txt'), 'w') as f:
            for file_name in test_files:
                f.write(f"{file_name.split('.')[0]}\n")
        with open(os.path.join(imageSets_dir, 'trainval.txt'), 'w') as f:
            for file_name in trainval_files:
                f.write(f"{file_name.split('.')[0]}\n")
                
    def gen_kitti_format(self, sequences=None):
        """生成KITTI格式数据集"""
        print("Creating KITTI directory structure...")
        self.create_kitti_directories()
        
        # split dataset according to ImageSets
        imageSets_dir = os.path.join(self.output_root, 'ImageSets')
        train_lists = os.path.join(imageSets_dir, 'train.txt')
        val_lists = os.path.join(imageSets_dir, 'val.txt')
        test_lists = os.path.join(imageSets_dir, 'test.txt')
        
        # create trainng datasets
        with open(train_lists, 'r') as f:
            train_files = [line.strip() for line in f.readlines()]
        for file_name in train_files:
            # copy image files
            src_image_path = os.path.join(self.output_root, 'image_2', f"{file_name}.jpg")
            dst_image_path = os.path.join(self.output_root, 'pandaset-kitti', 'training', 'image_2', f"{file_name}.jpg")
            if os.path.exists(src_image_path):
                shutil.copy2(src_image_path, dst_image_path)
            
            # copy velodyne files
            src_velodyne_path = os.path.join(self.output_root, 'velodyne', f"{file_name}.bin")
            dst_velodyne_path = os.path.join(self.output_root, 'pandaset-kitti','training', 'velodyne', f"{file_name}.bin")
            if os.path.exists(src_velodyne_path):
                shutil.copy2(src_velodyne_path, dst_velodyne_path)
                
            # copy label files
            src_label_path = os.path.join(self.output_root, 'label_2', f"{file_name}.txt")
            dst_label_path = os.path.join(self.output_root, 'pandaset-kitti', 'training', 'label_2', f"{file_name}.txt")
            if os.path.exists(src_label_path):
                shutil.copy2(src_label_path, dst_label_path)
            
            # copy calib files
            src_calib_path = os.path.join(self.output_root, 'calib', f"{file_name}.txt")
            dst_calib_path = os.path.join(self.output_root, 'pandaset-kitti', 'training', 'calib', f"{file_name}.txt")
            if os.path.exists(src_calib_path):
                shutil.copy2(src_calib_path, dst_calib_path)
                
        ## create testing datasets
        with open(test_lists, 'r') as f:
            test_files = [line.strip() for line in f.readlines()]
        for file_name in test_files:
            # copy image files
            src_image_path = os.path.join(self.output_root, 'image_2', f"{file_name}.jpg")
            dst_image_path = os.path.join(self.output_root, 'pandaset-kitti', 'testing', 'image_2', f"{file_name}.jpg")
            if os.path.exists(src_image_path):
                shutil.copy2(src_image_path, dst_image_path)
            
            # copy velodyne files
            src_velodyne_path = os.path.join(self.output_root, 'velodyne', f"{file_name}.bin")
            dst_velodyne_path = os.path.join(self.output_root, 'pandaset-kitti','testing', 'velodyne', f"{file_name}.bin")
            if os.path.exists(src_velodyne_path):
                shutil.copy2(src_velodyne_path, dst_velodyne_path)
                
            # copy label files
            src_label_path = os.path.join(self.output_root, 'label_2', f"{file_name}.txt")
            dst_label_path = os.path.join(self.output_root, 'pandaset-kitti', 'testing', 'label_2', f"{file_name}.txt")
            if os.path.exists(src_label_path):
                shutil.copy2(src_label_path, dst_label_path)
            
            # copy calib files
            src_calib_path = os.path.join(self.output_root, 'calib', f"{file_name}.txt")
            dst_calib_path = os.path.join(self.output_root, 'pandaset-kitti', 'testing', 'calib', f"{file_name}.txt")
            if os.path.exists(src_calib_path):
                shutil.copy2(src_calib_path, dst_calib_path)
        
        ## create validation datasets
        with open(val_lists, 'r') as f:
            val_files = [line.strip() for line in f.readlines()]
        for file_name in val_files:
            # copy image files
            src_image_path = os.path.join(self.output_root, 'image_2', f"{file_name}.jpg")
            dst_image_path = os.path.join(self.output_root, 'pandaset-kitti', 'val', 'image_2', f"{file_name}.jpg")
            if os.path.exists(src_image_path):
                shutil.copy2(src_image_path, dst_image_path)
            
            # copy velodyne files
            src_velodyne_path = os.path.join(self.output_root, 'velodyne', f"{file_name}.bin")
            dst_velodyne_path = os.path.join(self.output_root, 'pandaset-kitti','val', 'velodyne', f"{file_name}.bin")
            if os.path.exists(src_velodyne_path):
                shutil.copy2(src_velodyne_path, dst_velodyne_path)
                
            # copy label files
            src_label_path = os.path.join(self.output_root, 'label_2', f"{file_name}.txt")
            dst_label_path = os.path.join(self.output_root, 'pandaset-kitti', 'val', 'label_2', f"{file_name}.txt")
            if os.path.exists(src_label_path):
                shutil.copy2(src_label_path, dst_label_path)
            
            # copy calib files
            src_calib_path = os.path.join(self.output_root, 'calib', f"{file_name}.txt")
            dst_calib_path = os.path.join(self.output_root, 'pandaset-kitti', 'val', 'calib', f"{file_name}.txt")
            if os.path.exists(src_calib_path):
                shutil.copy2(src_calib_path, dst_calib_path)

        
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Convert PandaSet dataset to KITTI format')
    parser.add_argument('--pandaset_root', type=str, default='./pandaset',
                       help='PandaSet dataset root directory (default: ./pandaset)')
    parser.add_argument('--output_root', type=str, default='./pandaset-kitti',
                       help='Output KITTI format dataset directory (default: ./pandaset-kitti)')
    parser.add_argument('--sequences', type=str, nargs='+', default=None,
                       help='Specific sequences to convert (default: auto-detect all)')
    parser.add_argument('--train_ratio', type=float, default=0.7,
                       help='Training set ratio (default: 0.7)')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                       help='Validation set ratio (default: 0.2)')
    parser.add_argument('--encode_img', action='store_true',
                       help='Encode images as binary files (.bin) instead of PNG files')
    
    return parser.parse_args()


if __name__ == "__main__":
    # 解析命令行参数
    args = parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.pandaset_root):
        print(f"Error: PandaSet data directory not found: {args.pandaset_root}")
        print("Please make sure the pandaset folder exists and contains the dataset.")
        print("Expected structure:")
        print("  pandaset/")
        print("    ├── 001/")
        print("    ├── 002/")
        print("    └── ...")
        exit(1)
    
    print(f"PandaSet data root: {os.path.abspath(args.pandaset_root)}")
    print(f"Output root: {os.path.abspath(args.output_root)}")
    print(f"Encode images: {args.encode_img}")
    if args.encode_img:
        print("  - Images will be saved as binary .bin files")
    else:
        print("  - Images will be saved as .jpg files")
    
    # 创建转换器
    converter = PandaSetToKittiConverter(args.pandaset_root, args.output_root, args.encode_img)
    
    # 转换数据集
    converter.convert_dataset(sequences=args.sequences)
    
    # split train/test and val
    converter.gen_imagesets(train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    
    # generate train/val/test sets 
    converter.gen_kitti_format(sequences=args.sequences)
    print("KITTI format dataset generated successfully!")
