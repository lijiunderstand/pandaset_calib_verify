import os
import numpy as np
import json
import cv2
from PIL import Image
import shutil
from pathlib import Path
import glob
from scipy.spatial.transform import Rotation as R
import open3d as o3d
import argparse

class DairV2XToKittiConverter:
    def __init__(self, dair_v2x_root, output_root, encode_img=False):
        """
        DAIR-V2X-I到KITTI格式转换器
        
        Args:
            dair_v2x_root: DAIR-V2X-I数据集根目录
            output_root: 输出KITTI格式数据集目录
            encode_img: 是否将图像编码为二进制文件 (True: 编码为.bin文件, False: 保存为.png文件)
        """
        self.dair_v2x_root = dair_v2x_root
        self.output_root = output_root
        self.encode_img = encode_img
        
        # KITTI类别映射 (DAIR-V2X -> KITTI)
        self.class_mapping = {
            'Car': 'Car',
            'Truck': 'Truck', 
            'Van': 'Van',
            'Bus': 'Tram',  # KITTI中没有Bus，映射到Tram
            'Pedestrian': 'Pedestrian',
            'Cyclist': 'Cyclist',
            'Tricyclist': 'Cyclist',  # 三轮车映射到自行车
            'Motorcyclist': 'Cyclist',  # 摩托车映射到自行车
            'Barrowlist': 'DontCare',  # 手推车忽略
            'Trafficcone': 'DontCare',  # 交通锥忽略
            'Unknown': 'DontCare'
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
        
    def create_kitti_directories(self):
        """创建KITTI格式目录结构"""
        dirs = [
            'training/image_2',      # 左相机图像
            'training/velodyne',     # 点云数据
            'training/label_2',      # 3D标签
            'training/calib',        # 标定文件
            'testing/image_2',
            'testing/velodyne', 
            'testing/calib'
        ]
        
        for dir_path in dirs:
            os.makedirs(os.path.join(self.output_root, dir_path), exist_ok=True)
    
    def load_json(self, file_path):
        """加载JSON文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading JSON file {file_path}: {e}")
            return None
    
    def read_pcd_file(self, pcd_path):
        """读取PCD格式点云文件"""
        try:
            pcd = o3d.io.read_point_cloud(pcd_path)
            points = np.asarray(pcd.points)
            
            # 如果有强度信息，尝试提取
            if hasattr(pcd, 'colors') and len(pcd.colors) > 0:
                # 假设强度存储在颜色的第一个通道
                colors = np.asarray(pcd.colors)
                intensity = colors[:, 0]
                points_with_intensity = np.hstack([points, intensity.reshape(-1, 1)])
                return points_with_intensity
            else:
                # 没有强度信息，添加零强度
                intensity = np.zeros((len(points), 1))
                points_with_intensity = np.hstack([points, intensity])
                return points_with_intensity
                
        except Exception as e:
            print(f"Error reading PCD file {pcd_path}: {e}")
            return np.array([])
    
    def virtual_lidar_to_kitti_ego(self, points_virtual_lidar):
        """
        将DAIR-V2X虚拟LiDAR坐标系转换为KITTI标准ego坐标系
        
        虚拟LiDAR: x=front, y=left, z=up
        KITTI ego: x=front, y=left, z=up
        
        由于坐标系定义相同，直接返回原始点云
        
        Args:
            points_virtual_lidar: 虚拟LiDAR坐标系下的点 (N, 3)
        Returns:
            points_kitti: KITTI ego坐标系下的点 (N, 3)
        """
        return points_virtual_lidar
    
    def convert_lidar_data(self, pcd_path, frame_id, split):
        """转换LiDAR数据"""
        try:
            if not os.path.exists(pcd_path):
                print(f"    Warning: PCD file not found: {pcd_path}")
                output_path = os.path.join(self.output_root, split, 'velodyne', f'{frame_id}.bin')
                np.array([], dtype=np.float32).tofile(output_path)
                return
            
            # 读取点云数据
            points_data = self.read_pcd_file(pcd_path)
            
            if len(points_data) == 0:
                print(f"    Warning: Empty lidar data for frame {frame_id}")
                output_path = os.path.join(self.output_root, split, 'velodyne', f'{frame_id}.bin')
                np.array([], dtype=np.float32).tofile(output_path)
                return
            
            # 提取坐标和强度
            points_virtual_lidar = points_data[:, :3]  # x, y, z
            if points_data.shape[1] >= 4:
                intensity = points_data[:, 3]
            else:
                intensity = np.zeros(len(points_virtual_lidar))
            
            # 转换到KITTI标准ego坐标系（坐标系相同，直接复制）
            points_kitti_ego = self.virtual_lidar_to_kitti_ego(points_virtual_lidar)
            
            # 组合为KITTI格式 [x, y, z, intensity]
            kitti_points = np.hstack([points_kitti_ego, intensity.reshape(-1, 1)])
            
            # 保存为二进制文件
            output_path = os.path.join(self.output_root, split, 'velodyne', f'{frame_id}.bin')
            kitti_points.astype(np.float32).tofile(output_path)
            
            print(f"    Converted {len(points_kitti_ego)} points to KITTI ego coordinate system")
            
        except Exception as e:
            print(f"    Error converting lidar data for frame {frame_id}: {e}")
            output_path = os.path.join(self.output_root, split, 'velodyne', f'{frame_id}.bin')
            np.array([], dtype=np.float32).tofile(output_path)
    
    def convert_camera_data(self, image_path, frame_id, split):
        """转换相机图像"""
        try:
            if not os.path.exists(image_path):
                print(f"    Warning: Image file not found: {image_path}")
                return
            
            if self.encode_img:
                # 编码模式：读取图像并保存为二进制文件
                output_path = os.path.join(self.output_root, split, 'image_2', f'{frame_id}.bin')
                
                # 读取图像
                image = cv2.imread(image_path)
                if image is None:
                    print(f"    Warning: Failed to read image: {image_path}")
                    return
                
                # 编码为二进制
                encoded_img = self.encode_image(image, flag=True)
                
                # 保存二进制文件
                with open(output_path, 'wb') as f:
                    f.write(encoded_img.tobytes())
                    
                print(f"    Encoded image to binary: {os.path.basename(output_path)}")
            else:
                # 直接拷贝模式：拷贝原始图像文件并重命名
                # 检测原始文件扩展名
                _, ext = os.path.splitext(image_path)
                if not ext:
                    ext = '.jpg'  # 默认扩展名
                
                output_path = os.path.join(self.output_root, split, 'image_2', f'{frame_id}{ext}')
                
                # 直接拷贝文件
                import shutil
                shutil.copy2(image_path, output_path)
                
                print(f"    Copied image: {os.path.basename(image_path)} -> {os.path.basename(output_path)}")
            
        except Exception as e:
            print(f"    Error converting camera data for frame {frame_id}: {e}")
            import traceback
            traceback.print_exc()
    
    def generate_calibration_file(self, frame_id, split, camera_intrinsic_path, virtual_lidar_to_camera_path):
        """生成KITTI格式标定文件"""
        try:
            # 加载相机内参
            camera_intrinsic = self.load_json(camera_intrinsic_path)
            if camera_intrinsic is None:
                print(f"    Warning: Could not load camera intrinsics for frame {frame_id}")
                camera_intrinsic = {}
            
            # 解析相机内参矩阵
            if 'cam_K' in camera_intrinsic:
                K = np.array(camera_intrinsic['cam_K']).reshape(3, 3)
            else:
                # 默认内参
                K = np.array([[1000, 0, 960], [0, 1000, 540], [0, 0, 1]])
                print(f"    Warning: Using default camera intrinsics for frame {frame_id}")
            
            # 投影矩阵 P2 = K @ [I | 0]
            P2 = np.hstack([K, np.zeros((3, 1))])
            
            # 加载虚拟LiDAR到相机的外参
            extrinsic_data = self.load_json(virtual_lidar_to_camera_path)
            if extrinsic_data is not None:
                # 构建4x4变换矩阵
                R = np.array(extrinsic_data['rotation']).reshape(3, 3)
                t = np.array(extrinsic_data['translation']).reshape(3, 1)
                
                T_velo_to_cam = np.eye(4)
                T_velo_to_cam[:3, :3] = R
                T_velo_to_cam[:3, 3] = t.flatten()
                
                Tr_velo_to_cam = T_velo_to_cam[:3, :]  # 3x4变换矩阵
            else:
                # 使用单位矩阵作为默认值
                Tr_velo_to_cam = np.eye(3, 4)
                print(f"    Warning: Using identity transform for frame {frame_id}")
            
            # 写入标定文件
            calib_path = os.path.join(self.output_root, split, 'calib', f'{frame_id}.txt')
            with open(calib_path, 'w') as f:
                f.write(f"P0: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P1: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P2: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"P3: {' '.join(map(str, P2.flatten()))}\n")
                f.write(f"R0_rect: {' '.join(map(str, np.eye(3).flatten()))}\n")
                f.write(f"Tr_velo_to_cam: {' '.join(map(str, Tr_velo_to_cam.flatten()))}\n")
                f.write(f"Tr_imu_to_velo: {' '.join(map(str, np.eye(3, 4).flatten()))}\n")
            
        except Exception as e:
            print(f"    Error generating calibration file for frame {frame_id}: {e}")
            import traceback
            traceback.print_exc()
    
    def convert_3d_annotations(self, label_path, frame_id, virtual_lidar_to_camera_path):
        """转换3D标注到KITTI格式"""
        try:
            if not os.path.exists(label_path):
                print(f"    Warning: Label file not found: {label_path}")
                # 创建空标注文件
                output_path = os.path.join(self.output_root, 'training', 'label_2', f'{frame_id}.txt')
                open(output_path, 'w').close()
                return
            
            # 读取标注文件
            label_data = self.load_json(label_path)
            if label_data is None or len(label_data) == 0:
                print(f"    Warning: Empty or invalid label file: {label_path}")
                output_path = os.path.join(self.output_root, 'training', 'label_2', f'{frame_id}.txt')
                open(output_path, 'w').close()
                return
            
            # 加载外参用于可见性检查
            extrinsic_data = self.load_json(virtual_lidar_to_camera_path)
            T_velo_to_cam = np.eye(4)
            if extrinsic_data is not None:
                R = np.array(extrinsic_data['rotation']).reshape(3, 3)
                t = np.array(extrinsic_data['translation']).reshape(3, 1)
                T_velo_to_cam[:3, :3] = R
                T_velo_to_cam[:3, 3] = t.flatten()
            
            kitti_labels = []
            
            for obj in label_data:
                try:
                    # 映射类别
                    obj_type = obj.get('type', 'Unknown')
                    kitti_class = self.class_mapping.get(obj_type, 'DontCare')
                    
                    # 跳过DontCare类别
                    if kitti_class == 'DontCare':
                        continue
                    
                    # 3D边界框参数
                    if '3d_location' in obj and '3d_dimensions' in obj:
                        # 中心点位置 (虚拟LiDAR坐标系)
                        location = obj['3d_location']
                        center_virtual_lidar = np.array([
                            float(location['x']), 
                            float(location['y']), 
                            float(location['z'])
                        ])
                        
                        # 尺寸
                        dimensions = obj['3d_dimensions']
                        h = float(dimensions['h'])  # 高度
                        w = float(dimensions['w'])  # 宽度
                        l = float(dimensions['l'])  # 长度
                        
                        # 旋转角度
                        rotation_y = float(obj.get('rotation', 0.0))
                        
                        # 转换到KITTI ego坐标系（坐标系相同，直接复制）
                        center_kitti_ego = self.virtual_lidar_to_kitti_ego(center_virtual_lidar.reshape(1, 3))[0]
                        
                        # 转换到相机坐标系进行可见性检查
                        center_ego_homo = np.append(center_kitti_ego, 1)
                        center_camera = (T_velo_to_cam @ center_ego_homo)[:3]
                        
                        # 过滤相机后方的物体
                        if center_camera[2] <= 0:
                            continue
                        
                        # KITTI格式参数
                        truncated = float(obj.get('truncated', 0.0))
                        occluded = int(obj.get('occluded', 0))
                        alpha = float(obj.get('alpha', rotation_y))  # 观察角度
                        
                        # 2D边界框 (如果有的话)
                        if '2d_box' in obj:
                            bbox_2d = obj['2d_box']
                            x1 = float(bbox_2d['xmin'])
                            y1 = float(bbox_2d['ymin'])
                            x2 = float(bbox_2d['xmax'])
                            y2 = float(bbox_2d['ymax'])
                        else:
                            # 使用默认值
                            x1, y1, x2, y2 = 0, 0, 50, 50
                        
                        # 3D信息 (KITTI ego坐标系下)
                        x, y, z = center_kitti_ego
                        ry = rotation_y
                        
                        # 构造KITTI标注行
                        label_line = f"{kitti_class} {truncated:.2f} {occluded} {alpha:.6f} " \
                                   f"{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} " \
                                   f"{h:.2f} {w:.2f} {l:.2f} {x:.2f} {y:.2f} {z:.2f} {ry:.6f}"
                        
                        kitti_labels.append(label_line)
                        
                except Exception as e:
                    print(f"    Error processing object in {label_path}: {e}")
                    continue
            
            # 保存标注文件
            output_path = os.path.join(self.output_root, 'training', 'label_2', f'{frame_id}.txt')
            with open(output_path, 'w') as f:
                for label in kitti_labels:
                    f.write(label + '\n')
            
            print(f"    Saved {len(kitti_labels)} annotations")
            
        except Exception as e:
            print(f"    Error converting annotations for frame {frame_id}: {e}")
            import traceback
            traceback.print_exc()
            # 创建空标注文件
            output_path = os.path.join(self.output_root, 'training', 'label_2', f'{frame_id}.txt')
            open(output_path, 'w').close()
    
    def convert_dataset(self, data_split='training', max_frames=None):
        """转换数据集"""
        print("Creating KITTI directory structure...")
        self.create_kitti_directories()
        
        # 检查data_info.json
        data_info_path = os.path.join(self.dair_v2x_root, 'data_info.json')
        if not os.path.exists(data_info_path):
            print(f"Error: data_info.json not found at {data_info_path}")
            return
        
        print(f"Found data_info.json: {data_info_path}")
        
        # 读取数据信息
        data_info = self.load_json(data_info_path)
        if data_info is None:
            print("Error: Failed to load data_info.json")
            return
        
        print(f"Total frames in data_info.json: {len(data_info)}")
        
        # 处理每一帧数据
        frame_count = 0
        processed_count = 0
        
        for frame_info in data_info:
            if max_frames and frame_count >= max_frames:
                break
                
            frame_count += 1
            frame_id = f"{frame_count-1:06d}"
            
            try:
                print(f"Processing frame {frame_id} ({frame_count}/{len(data_info)})...")
                
                # 获取文件路径（相对于数据集根目录）
                image_path = os.path.join(self.dair_v2x_root, frame_info.get('image_path', ''))
                pointcloud_path = os.path.join(self.dair_v2x_root, frame_info.get('pointcloud_path', ''))
                camera_intrinsic_path = os.path.join(self.dair_v2x_root, frame_info.get('calib_camera_intrinsic_path', ''))
                virtual_lidar_to_camera_path = os.path.join(self.dair_v2x_root, frame_info.get('calib_virtuallidar_to_camera_path', ''))
                
                # 标注文件路径
                label_virtuallidar_path = os.path.join(self.dair_v2x_root, frame_info.get('label_lidar_std_path', ''))
                
                # 转换数据
                self.convert_lidar_data(pointcloud_path, frame_id, data_split)
                self.convert_camera_data(image_path, frame_id, data_split)
                self.generate_calibration_file(frame_id, data_split, camera_intrinsic_path, virtual_lidar_to_camera_path)
                
                # 只有训练集才转换标注
                if data_split == 'training':
                    self.convert_3d_annotations(label_virtuallidar_path, frame_id, virtual_lidar_to_camera_path)
                
                processed_count += 1
                print(f"  Frame {frame_id} processed successfully")
                
            except Exception as e:
                print(f"  Error processing frame {frame_id}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\nConversion completed!")
        print(f"Processed: {processed_count}/{frame_count} frames")
        print(f"Output directory: {self.output_root}")
        print(f"\n重要说明:")
        print(f"1. 转换后的点云数据在KITTI标准ego坐标系下")
        print(f"2. 坐标系: x=front, y=left, z=up")
        print(f"3. 标定参数已按KITTI格式生成")
        print(f"4. 类别映射: {self.class_mapping}")
        print(f"5. 可以使用KITTI工具进行标定验证")


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Convert DAIR-V2X-I dataset to KITTI format')
    parser.add_argument('--dair_v2x_root', type=str, default='./dair-v2x-i',
                       help='DAIR-V2X-I dataset root directory (default: ./dair-v2x-i)')
    parser.add_argument('--output_root', type=str, default='./dair-v2x-i-kitti',
                       help='Output KITTI format dataset directory (default: ./dair-v2x-i-kitti)')
    parser.add_argument('--data_split', type=str, default='training', choices=['training', 'testing'],
                       help='Data split to convert (default: training)')
    parser.add_argument('--max_frames', type=int, default=None,
                       help='Maximum number of frames to convert (default: all)')
    parser.add_argument('--encode_img', action='store_true',
                       help='Encode images as binary files (.bin) instead of jpg files')
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_args()
    
    # 检查输入目录是否存在
    if not os.path.exists(args.dair_v2x_root):
        print(f"Error: DAIR-V2X-I data directory not found: {args.dair_v2x_root}")
        print("Please make sure the dair-v2x-i folder exists and contains the dataset.")
        print("Expected structure:")
        print("  dair-v2x-i/")
        print("    ├── data_info.json")
        print("    ├── velodyne/")
        print("    ├── image/")
        print("    ├── calib/")
        print("    └── label/")
        return
    
    print(f"DAIR-V2X-I data root: {os.path.abspath(args.dair_v2x_root)}")
    print(f"Output root: {os.path.abspath(args.output_root)}")
    print(f"Data split: {args.data_split}")
    print(f"Max frames: {args.max_frames if args.max_frames else 'All'}")
    print(f"Encode images: {args.encode_img}")
    if args.encode_img:
        print("  - Images will be saved as binary .bin files")
    else:
        print("  - Images will be saved as .png files")
    
    # 创建转换器
    converter = DairV2XToKittiConverter(args.dair_v2x_root, args.output_root, args.encode_img)
    
    # 转换数据集
    converter.convert_dataset(
        data_split=args.data_split,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
