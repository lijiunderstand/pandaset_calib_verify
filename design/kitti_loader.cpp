#include "kitti_loader.h"
#include <iomanip>
#include <set>
// OpenCV for image processing
#include <opencv2/opencv.hpp>
#include <fstream>

/*************************************************************************************************
 * @brief Utility functions implementation
 *************************************************************************************************/
namespace KittiLoaderUtils {
    void logInfo(const std::string& message) {
        std::cout << "[INFO] " << message << std::endl;
    }
    
    void logWarning(const std::string& message) {
        std::cout << "[WARNING] " << message << std::endl;
    }
    
    void logError(const std::string& message) {
        std::cerr << "[ERROR] " << message << std::endl;
    }
    
    // Delegate to global inline functions from header
    std::string getFileExtension(const std::string& file_path) {
        return get_file_extension(file_path);
    }
    
    std::string getFileNameWithoutExtension(const std::string& file_path) {
        return get_filename_without_extension(file_path);
    }
    
    std::string joinPath(const std::string& path1, const std::string& path2) {
        return join_path(path1, path2);
    }
    
    void printMatrix3x3(const float* matrix, const std::string& name) {
        std::cout << name << ":" << std::endl;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                std::cout << std::setw(12) << std::fixed << std::setprecision(6) 
                         << matrix[i * 3 + j] << " ";
            }
            std::cout << std::endl;
        }
    }
    
    void printMatrix4x4(const float* matrix, const std::string& name) {
        std::cout << name << ":" << std::endl;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                std::cout << std::setw(12) << std::fixed << std::setprecision(6) 
                         << matrix[i * 4 + j] << " ";
            }
            std::cout << std::endl;
        }
    }
    
    Transform4x4 multiplyTransforms(const Transform4x4& t1, const Transform4x4& t2) {
        Transform4x4 result;
        memset(result.data, 0, sizeof(result.data));
        
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < 4; ++k) {
                    result(i, j) += t1(i, k) * t2(k, j);
                }
            }
        }
        return result;
    }
    
    Transform4x4 invertTransform(const Transform4x4& transform) {
        // Simplified inversion for rigid body transformations
        // For general 4x4 matrix inversion, more complex implementation needed
        Transform4x4 result;
        
        // Extract rotation part (3x3) and transpose it
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                result(i, j) = transform(j, i);
            }
        }
        
        // Compute -R^T * t
        result(0, 3) = -(result(0, 0) * transform(0, 3) + result(0, 1) * transform(1, 3) + result(0, 2) * transform(2, 3));
        result(1, 3) = -(result(1, 0) * transform(0, 3) + result(1, 1) * transform(1, 3) + result(1, 2) * transform(2, 3));
        result(2, 3) = -(result(2, 0) * transform(0, 3) + result(2, 1) * transform(1, 3) + result(2, 2) * transform(2, 3));
        
        // Bottom row remains [0 0 0 1]
        result(3, 0) = result(3, 1) = result(3, 2) = 0.0f;
        result(3, 3) = 1.0f;
        
        return result;
    }
}

/*************************************************************************************************
 * @brief KittiDataLoader implementation
 *************************************************************************************************/

KittiDataLoader::KittiDataLoader(const std::string& data_root, const DatasetConfig& config)
    : config_(config), pointcloud_loaded_(false), calibration_loaded_(false), labels_loaded_(false) {
    
    if (config_.dataset_type.empty()) {
        config_ = createKittiConfig(); // Default to KITTI
    }
    
    setDataRoot(data_root);
    initializeCameraArrays();
}

bool KittiDataLoader::setDataRoot(const std::string& data_root) {
    paths_.data_root = data_root;
    
    // Build camera paths - conditionally use multiple cameras or just first one
    paths_.camera_paths.clear();
    if (config_.use_multiple_cameras && config_.has_multiple_cameras) {
        // Use all available cameras
        for (const auto& camera_folder : config_.camera_folders) {
            paths_.camera_paths.push_back(KittiLoaderUtils::joinPath(data_root, camera_folder));
        }
    } else {
        // Use only the first camera
        if (!config_.camera_folders.empty()) {
            paths_.camera_paths.push_back(KittiLoaderUtils::joinPath(data_root, config_.camera_folders[0]));
        }
    }
    
    paths_.pointcloud_path = KittiLoaderUtils::joinPath(data_root, config_.pointcloud_folder);
    paths_.calib_path = KittiLoaderUtils::joinPath(data_root, config_.calib_folder);
    
    // Build label paths - corresponding to camera paths
    paths_.label_paths.clear();
    if (config_.use_multiple_cameras && config_.has_multiple_cameras && !config_.label_folders.empty()) {
        // Use all available label folders
        for (const auto& label_folder : config_.label_folders) {
            paths_.label_paths.push_back(KittiLoaderUtils::joinPath(data_root, label_folder));
        }
    } else if (!config_.label_folders.empty()) {
        // Use only the first label folder
        paths_.label_paths.push_back(KittiLoaderUtils::joinPath(data_root, config_.label_folders[0]));
    }
    
    // Verify at least one path exists
    bool valid = file_exists(data_root);
    if (!valid) {
        KittiLoaderUtils::logError("Data root does not exist: " + data_root);
        return false;
    }
    
    KittiLoaderUtils::logInfo("Set data root to: " + data_root);
    return true;
}

bool KittiDataLoader::setDatasetConfig(const DatasetConfig& config) {
    config_ = config;
    initializeCameraArrays();
    return setDataRoot(paths_.data_root);
}

void KittiDataLoader::enableMultipleCameras(bool enable) {
    if (config_.has_multiple_cameras) {
        config_.use_multiple_cameras = enable;
        // Re-initialize arrays based on new camera count
        initializeCameraArrays();
        // Rebuild paths
        setDataRoot(paths_.data_root);
        KittiLoaderUtils::logInfo(enable ? "Multiple cameras enabled" : "Multiple cameras disabled");
    } else {
        KittiLoaderUtils::logWarning("Dataset does not support multiple cameras");
    }
}

void KittiDataLoader::initializeCameraArrays() {
    // Determine camera count based on use_multiple_cameras setting
    size_t camera_count;
    if (config_.use_multiple_cameras && config_.has_multiple_cameras) {
        camera_count = config_.camera_folders.size();
    } else {
        camera_count = config_.camera_folders.empty() ? 0 : 1;
    }
    
    cached_images_.resize(camera_count);
    images_loaded_.resize(camera_count, false);
    cached_camera_params_.resize(camera_count);
}

DatasetConfig KittiDataLoader::createKittiConfig() {
    DatasetConfig config;
    config.dataset_type = "kitti";
    config.camera_folders = {"image_2"};
    config.pointcloud_folder = "velodyne";
    config.calib_folder = "calib";
    config.label_folders = {"label_2"};  // Corresponding to image_2
    config.images_are_encoded = false;
    config.has_multiple_cameras = false;
    config.use_multiple_cameras = false;
    return config;
}

DatasetConfig KittiDataLoader::createPandasetConfig() {
    DatasetConfig config;
    config.dataset_type = "pandaset";
    config.camera_folders = {"image_2"}; // May have multiple cameras
    config.pointcloud_folder = "velodyne";
    config.calib_folder = "calib";
    config.label_folders = {"label_2"}; // Label folders corresponding to cameras
    config.images_are_encoded = true; // May have encoded images
    config.has_multiple_cameras = false;
    config.use_multiple_cameras = false; // Default to use only first camera (image_2)
    return config;
}

DatasetConfig KittiDataLoader::createDairV2XConfig() {
    DatasetConfig config;
    config.dataset_type = "dair-v2x-i";
    config.camera_folders = {"image_2"};
    config.pointcloud_folder = "velodyne";
    config.calib_folder = "calib";
    config.label_folders = {"label_2"};  // Corresponding to image_2
    config.images_are_encoded = true; // May have encoded images
    config.has_multiple_cameras = false;
    config.use_multiple_cameras = false;
    return config;
}

std::string KittiDataLoader::buildFilePath(const std::string& sample_id, FileType type, int camera_id) const {
    switch (type) {
        case FileType::POINTCLOUD:
            return KittiLoaderUtils::joinPath(paths_.pointcloud_path, sample_id + ".bin");
            
        case FileType::IMAGE: {
            if (camera_id >= 0 && camera_id < static_cast<int>(paths_.camera_paths.size())) {
                std::string base_path = paths_.camera_paths[camera_id];
                
                // Try different extensions
                std::vector<std::string> extensions = getImageExtensions();
                for (const auto& ext : extensions) {
                    std::string file_path = KittiLoaderUtils::joinPath(base_path, sample_id + ext);
                    if (fileExists(file_path)) {
                        return file_path;
                    }
                }
                
                // Default to .png if none found
                return KittiLoaderUtils::joinPath(base_path, sample_id + ".png");
            }
            return "";
        }
        
        case FileType::CALIBRATION:
            return KittiLoaderUtils::joinPath(paths_.calib_path, sample_id + ".txt");
            
        case FileType::LABEL: {
            // Use corresponding label path for the camera_id
            if (camera_id >= 0 && camera_id < static_cast<int>(paths_.label_paths.size())) {
                return KittiLoaderUtils::joinPath(paths_.label_paths[camera_id], sample_id + ".txt");
            } else if (!paths_.label_paths.empty()) {
                // Fall back to first label path if camera_id is out of range
                return KittiLoaderUtils::joinPath(paths_.label_paths[0], sample_id + ".txt");
            } else {
                return ""; // No label paths configured
            }
        }
            
        default:
            return "";
    }
}

std::vector<std::string> KittiDataLoader::getImageExtensions() const {
    if (config_.images_are_encoded) {
        return {".bin", ".png", ".jpg", ".jpeg"};
    } else {
        return {".png", ".jpg", ".jpeg", ".bin"};
    }
}

bool KittiDataLoader::fileExists(const std::string& file_path) const {
    return file_exists(file_path);
}

bool KittiDataLoader::isEncodedImageFile(const std::string& file_path) const {
    return KittiLoaderUtils::getFileExtension(file_path) == ".bin";
}

void KittiDataLoader::clearCache() {
    cached_pointcloud_.clear();
    for (auto& img : cached_images_) {
        img = ImageData();
    }
    cached_transforms_.clear();
    for (auto& params : cached_camera_params_) {
        params = CameraParams();
    }
    cached_ground_truth_.clear();
    
    pointcloud_loaded_ = false;
    std::fill(images_loaded_.begin(), images_loaded_.end(), false);
    calibration_loaded_ = false;
    labels_loaded_ = false;
}

// === SAMPLE ID BASED LOADING ===
bool KittiDataLoader::loadSample(const std::string& sample_id) {
    current_sample_id_ = sample_id;
    clearCache();
    
    bool success = true;
    
    // Try to load each component
    if (fileExists(buildFilePath(sample_id, FileType::POINTCLOUD))) {
        success &= loadPointCloud(sample_id);
    }
    
    // Load all available cameras
    for (int cam_id = 0; cam_id < getCameraCount(); ++cam_id) {
        if (fileExists(buildFilePath(sample_id, FileType::IMAGE, cam_id))) {
            success &= loadImage(sample_id, cam_id);
        }
    }
    
    if (fileExists(buildFilePath(sample_id, FileType::CALIBRATION))) {
        success &= loadCalibration(sample_id);
    }
    
    if (fileExists(buildFilePath(sample_id, FileType::LABEL))) {
        success &= loadLabels(sample_id);
    }
    
    return success;
}

bool KittiDataLoader::loadPointCloud(const std::string& sample_id) {
    current_sample_id_ = sample_id;
    std::string file_path = buildFilePath(sample_id, FileType::POINTCLOUD);
    return loadPointCloudFromPath(file_path);
}

bool KittiDataLoader::loadImage(const std::string& sample_id, int camera_id) {
    current_sample_id_ = sample_id;
    std::string file_path = buildFilePath(sample_id, FileType::IMAGE, camera_id);
    return loadImageFromPath(file_path, camera_id);
}

bool KittiDataLoader::loadCalibration(const std::string& sample_id) {
    current_sample_id_ = sample_id;
    std::string file_path = buildFilePath(sample_id, FileType::CALIBRATION);
    return loadCalibrationFromPath(file_path);
}

bool KittiDataLoader::loadLabels(const std::string& sample_id, int camera_id) {
    current_sample_id_ = sample_id;
    std::string file_path = buildFilePath(sample_id, FileType::LABEL, camera_id);
    return loadLabelsFromPath(file_path);
}

// === FILE PATH BASED LOADING ===
bool KittiDataLoader::loadPointCloudFromPath(const std::string& file_path) {
    if (!fileExists(file_path)) {
        KittiLoaderUtils::logWarning("Point cloud file not found: " + file_path);
        return false;
    }
    
    bool success = loadPointCloudFromFile(file_path);
    pointcloud_loaded_ = success;
    if (success) {
        KittiLoaderUtils::logInfo("Loaded point cloud from: " + file_path);
    }
    return success;
}

bool KittiDataLoader::loadImageFromPath(const std::string& file_path, int camera_id) {
    if (!fileExists(file_path)) {
        KittiLoaderUtils::logWarning("Image file not found: " + file_path);
        return false;
    }
    
    if (camera_id < 0 || camera_id >= getCameraCount()) {
        KittiLoaderUtils::logError("Invalid camera ID: " + std::to_string(camera_id));
        return false;
    }
    
    bool success = loadImageFromFile(file_path, camera_id);
    if (success && camera_id < static_cast<int>(images_loaded_.size())) {
        images_loaded_[camera_id] = true;
        KittiLoaderUtils::logInfo("Loaded image from: " + file_path);
    }
    return success;
}

bool KittiDataLoader::loadCalibrationFromPath(const std::string& file_path) {
    if (!fileExists(file_path)) {
        KittiLoaderUtils::logWarning("Calibration file not found: " + file_path);
        return false;
    }
    
    bool success = loadCalibrationFromFile(file_path);
    calibration_loaded_ = success;
    if (success) {
        KittiLoaderUtils::logInfo("Loaded calibration from: " + file_path);
    }
    return success;
}

bool KittiDataLoader::loadLabelsFromPath(const std::string& file_path) {
    if (!fileExists(file_path)) {
        KittiLoaderUtils::logWarning("Label file not found: " + file_path);
        return false;
    }
    
    bool success = loadLabelsFromFile(file_path);
    labels_loaded_ = success;
    if (success) {
        KittiLoaderUtils::logInfo("Loaded labels from: " + file_path);
    }
    return success;
}

// === INTERNAL FILE LOADING IMPLEMENTATIONS ===
bool KittiDataLoader::loadPointCloudFromFile(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);
    if (!file.is_open()) {
        KittiLoaderUtils::logError("Failed to open point cloud file: " + file_path);
        return false;
    }
    
    // Get file size
    file.seekg(0, std::ios::end);
    size_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    
    // KITTI point cloud format: 4 float values per point (x, y, z, intensity)
    size_t num_points = file_size / (4 * sizeof(float));
    cached_pointcloud_.points.reserve(num_points);
    cached_pointcloud_.points.clear();
    
    std::vector<float> buffer(4);
    for (size_t i = 0; i < num_points; ++i) {
        file.read(reinterpret_cast<char*>(buffer.data()), 4 * sizeof(float));
        if (file) {
            cached_pointcloud_.points.emplace_back(buffer[0], buffer[1], buffer[2], buffer[3]);
        }
    }
    
    return !cached_pointcloud_.points.empty();
}

bool KittiDataLoader::loadImageFromFile(const std::string& file_path, int camera_id) {
    if (camera_id < 0 || camera_id >= static_cast<int>(cached_images_.size())) {
        KittiLoaderUtils::logError("Invalid camera ID: " + std::to_string(camera_id));
        return false;
    }
    
    ImageData& img_data = cached_images_[camera_id];
    
    // Check if this is an encoded file
    bool is_encoded = isEncodedImageFile(file_path);
    img_data.is_encoded = is_encoded;
    
    if (is_encoded) {
        // Load encoded binary data directly
        std::ifstream file(file_path, std::ios::binary);
        if (!file.is_open()) {
            KittiLoaderUtils::logError("Failed to open encoded image file: " + file_path);
            return false;
        }
        
        // Get file size and read entire file
        file.seekg(0, std::ios::end);
        size_t file_size = file.tellg();
        file.seekg(0, std::ios::beg);
        
        img_data.data.resize(file_size);
        file.read(reinterpret_cast<char*>(img_data.data.data()), file_size);
        
        // For encoded files, dimensions are unknown until decoded
        img_data.width = 0;
        img_data.height = 0;
        img_data.channels = 0;
        
        return !img_data.data.empty();
    } else {
        // Load unencoded image using OpenCV
        cv::Mat image = cv::imread(file_path, cv::IMREAD_COLOR);
        if (image.empty()) {
            KittiLoaderUtils::logError("Failed to load image with OpenCV: " + file_path);
            return false;
        }
        
        // Set image properties
        img_data.width = image.cols;
        img_data.height = image.rows;
        img_data.channels = image.channels();
        
        // Copy image data
        size_t data_size = img_data.width * img_data.height * img_data.channels;
        img_data.data.resize(data_size);
        std::memcpy(img_data.data.data(), image.data, data_size);
        
        return true;
    }
}

bool KittiDataLoader::loadCalibrationFromFile(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        KittiLoaderUtils::logError("Failed to open calibration file: " + file_path);
        return false;
    }
    
    cached_transforms_.clear();
    
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        std::string key;
        iss >> key;
        
        if (key.substr(0, 2) == "P0" || key.substr(0, 2) == "P1" || 
            key.substr(0, 2) == "P2" || key.substr(0, 2) == "P3") {
            // Camera projection matrix
            int cam_id = key[1] - '0';
            if (cam_id >= 0 && cam_id < static_cast<int>(cached_camera_params_.size())) {
                CameraParams& params = cached_camera_params_[cam_id];
                float p[12];
                for (int i = 0; i < 12; ++i) {
                    iss >> p[i];
                }
                
                // Extract intrinsics from projection matrix
                params.K(0, 0) = p[0];  // fx
                params.K(1, 1) = p[5];  // fy
                params.K(0, 2) = p[2];  // cx
                params.K(1, 2) = p[6];  // cy
                params.K(2, 2) = 1.0f;
            }
        }
        else if (key == "R0_rect:") {
            // Rectification rotation matrix
            Transform4x4 transform;
            for (int i = 0; i < 9; ++i) {
                float val;
                iss >> val;
                int row = i / 3;
                int col = i % 3;
                transform(row, col) = val;
            }
            transform(3, 3) = 1.0f;
            cached_transforms_["rect"] = transform;
        }
        else if (key == "Tr_velo_to_cam:") {
            // LiDAR to camera transformation
            Transform4x4 transform;
            for (int i = 0; i < 12; ++i) {
                iss >> transform.data[i];
            }
            transform.data[12] = 0; transform.data[13] = 0;
            transform.data[14] = 0; transform.data[15] = 1;
            cached_transforms_["lidar_to_camera"] = transform;
        }
        else if (key == "Tr_imu_to_velo:") {
            // IMU to LiDAR transformation
            Transform4x4 transform;
            for (int i = 0; i < 12; ++i) {
                iss >> transform.data[i];
            }
            transform.data[12] = 0; transform.data[13] = 0;
            transform.data[14] = 0; transform.data[15] = 1;
            cached_transforms_["imu_to_lidar"] = transform;
        }
    }
    
    return true;
}

bool KittiDataLoader::loadLabelsFromFile(const std::string& file_path) {
    std::ifstream file(file_path);
    if (!file.is_open()) {
        KittiLoaderUtils::logError("Failed to open label file: " + file_path);
        return false;
    }
    
    cached_ground_truth_.clear();
    
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        
        BBox3D bbox;
        std::string class_name;
        float truncated, occluded, alpha;
        float bbox_2d[4];
        
        // Parse KITTI label format
        iss >> class_name >> truncated >> occluded >> alpha;
        iss >> bbox_2d[0] >> bbox_2d[1] >> bbox_2d[2] >> bbox_2d[3];
        iss >> bbox.h >> bbox.w >> bbox.l;
        iss >> bbox.x >> bbox.y >> bbox.z;
        iss >> bbox.yaw;
        
        // Map class name to label ID
        if (class_name == "Car") bbox.label = 0;
        else if (class_name == "Pedestrian") bbox.label = 1;
        else if (class_name == "Cyclist") bbox.label = 2;
        else if (class_name == "Van") bbox.label = 3;
        else if (class_name == "Truck") bbox.label = 4;
        else bbox.label = -1;
        
        bbox.score = 1.0f;
        cached_ground_truth_.push_back(bbox);
    }
    
    return true;
}

// === DATA ACCESS METHODS ===
ImageData KittiDataLoader::getImage(int camera_id) const {
    if (camera_id >= 0 && camera_id < static_cast<int>(cached_images_.size())) {
        return cached_images_[camera_id];
    }
    return ImageData();
}

Transform4x4 KittiDataLoader::getTransform(const std::string& transform_name) const {
    auto it = cached_transforms_.find(transform_name);
    if (it != cached_transforms_.end()) {
        return it->second;
    }
    
    KittiLoaderUtils::logWarning("Transform not found: " + transform_name);
    return Transform4x4(); // Return identity
}

CameraParams KittiDataLoader::getCameraParams(int camera_id) const {
    if (camera_id >= 0 && camera_id < static_cast<int>(cached_camera_params_.size())) {
        return cached_camera_params_[camera_id];
    }
    
    KittiLoaderUtils::logWarning("Camera parameters not found for camera " + std::to_string(camera_id));
    return CameraParams();
}

// === STATUS CHECKING ===
bool KittiDataLoader::isImageLoaded(int camera_id) const {
    if (camera_id >= 0 && camera_id < static_cast<int>(images_loaded_.size())) {
        return images_loaded_[camera_id];
    }
    return false;
}

// === SAMPLE MANAGEMENT ===
std::vector<std::string> KittiDataLoader::scanSampleIds() const {
    std::vector<std::string> sample_ids;
    
    // Priority order: pointcloud > images > calibration > labels
    std::vector<std::string> search_paths;
    search_paths.push_back(paths_.pointcloud_path);
    if (!paths_.camera_paths.empty()) {
        search_paths.push_back(paths_.camera_paths[0]);
    }
    search_paths.push_back(paths_.calib_path);
    if (!paths_.label_paths.empty()) {
        search_paths.push_back(paths_.label_paths[0]);
    }
    
    std::vector<std::string> search_extensions = {
        ".bin",  // Point cloud
        ".png", ".jpg", ".jpeg",  // Images
        ".txt"   // Calibration and labels
    };
    
    // Try each search path until we find files
    for (const auto& search_path : search_paths) {
        if (search_path.empty() || !file_exists(search_path)) {
            continue;
        }
        
        std::vector<std::string> files = list_directory_files(search_path);
        std::set<std::string> unique_sample_ids; // Use set to avoid duplicates
        
        for (const auto& file : files) {
            // Extract sample ID (filename without extension)
            std::string sample_id = KittiLoaderUtils::getFileNameWithoutExtension(file);
            
            // Check if file has a valid extension
            std::string ext = KittiLoaderUtils::getFileExtension(file);
            bool valid_extension = false;
            for (const auto& valid_ext : search_extensions) {
                if (ext == valid_ext) {
                    valid_extension = true;
                    break;
                }
            }
            
            if (valid_extension && !sample_id.empty()) {
                unique_sample_ids.insert(sample_id);
            }
        }
        
        // Convert set to vector
        sample_ids.assign(unique_sample_ids.begin(), unique_sample_ids.end());
        
        // If we found samples, use them
        if (!sample_ids.empty()) {
            break;
        }
    }
    
    // Sort sample IDs (assuming they are numeric with zero padding)
    std::sort(sample_ids.begin(), sample_ids.end());
    
    return sample_ids;
}

std::vector<std::string> KittiDataLoader::getSampleList() const {
    return scanSampleIds();
}

size_t KittiDataLoader::getSampleCount() const {
    return getSampleList().size();
}

bool KittiDataLoader::hasSample(const std::string& sample_id) const {
    // Check if at least one file exists for this sample
    return fileExists(buildFilePath(sample_id, FileType::POINTCLOUD)) ||
           fileExists(buildFilePath(sample_id, FileType::IMAGE, 0)) ||
           fileExists(buildFilePath(sample_id, FileType::CALIBRATION)) ||
           fileExists(buildFilePath(sample_id, FileType::LABEL));
}

bool KittiDataLoader::isValid() const {
    return file_exists(paths_.data_root);
}

// === SELECTIVE LOADING METHODS ===
bool KittiDataLoader::loadOnlyPointCloud(const std::string& sample_id) {
    clearCache();
    return loadPointCloud(sample_id);
}

bool KittiDataLoader::loadOnlyImage(const std::string& sample_id, int camera_id) {
    clearCache();
    return loadImage(sample_id, camera_id);
}

bool KittiDataLoader::loadOnlyCalibration(const std::string& sample_id) {
    clearCache();
    return loadCalibration(sample_id);
}

bool KittiDataLoader::loadOnlyLabels(const std::string& sample_id, int camera_id) {
    clearCache();
    return loadLabels(sample_id, camera_id);
}

// === UTILITY METHODS ===
void KittiDataLoader::printLoadingStatus() const {
    std::cout << "=== Loading Status ===" << std::endl;
    std::cout << "Current Sample: " << current_sample_id_ << std::endl;
    std::cout << "Point Cloud: " << (pointcloud_loaded_ ? "Loaded" : "Not Loaded") << std::endl;
    
    for (int i = 0; i < getCameraCount(); ++i) {
        std::cout << "Camera " << i << " (" << config_.camera_folders[i] << "): " 
                  << (isImageLoaded(i) ? "Loaded" : "Not Loaded") << std::endl;
    }
    
    std::cout << "Calibration: " << (calibration_loaded_ ? "Loaded" : "Not Loaded") << std::endl;
    std::cout << "Labels: " << (labels_loaded_ ? "Loaded" : "Not Loaded") << std::endl;
}

void KittiDataLoader::printDatasetInfo() const {
    std::cout << "=== Dataset Information ===" << std::endl;
    std::cout << "Dataset Type: " << config_.dataset_type << std::endl;
    std::cout << "Data Root: " << paths_.data_root << std::endl;
    std::cout << "Camera Count: " << getCameraCount() << std::endl;
    
    // Show current camera configuration
    if (config_.has_multiple_cameras) {
        std::cout << "Multiple Cameras Available: Yes" << std::endl;
        std::cout << "Multiple Cameras Enabled: " << (config_.use_multiple_cameras ? "Yes" : "No") << std::endl;
        
        if (config_.use_multiple_cameras) {
            std::cout << "Available Cameras:" << std::endl;
            for (size_t i = 0; i < config_.camera_folders.size(); ++i) {
                std::cout << "  Camera " << i << ": " << config_.camera_folders[i] << std::endl;
            }
        } else {
            std::cout << "Active Camera: " << config_.camera_folders[0] << " (others disabled)" << std::endl;
        }
    } else {
        for (int i = 0; i < getCameraCount(); ++i) {
            std::cout << "  Camera " << i << ": " << config_.camera_folders[i] << std::endl;
        }
    }
    
    std::cout << "Point Cloud Folder: " << config_.pointcloud_folder << std::endl;
    std::cout << "Calibration Folder: " << config_.calib_folder << std::endl;
    
    // Show label folder configuration
    if (config_.has_multiple_cameras && config_.use_multiple_cameras && !config_.label_folders.empty()) {
        std::cout << "Label Folders:" << std::endl;
        for (size_t i = 0; i < config_.label_folders.size(); ++i) {
            std::cout << "  Camera " << i << " Labels: " << config_.label_folders[i] << std::endl;
        }
    } else if (!config_.label_folders.empty()) {
        std::cout << "Label Folder: " << config_.label_folders[0] << std::endl;
    }
    
    std::cout << "Images Are Encoded: " << (config_.images_are_encoded ? "Yes" : "No") << std::endl;
}
