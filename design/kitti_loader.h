#ifndef ENHANCED_KITTI_LOADER_H
#define ENHANCED_KITTI_LOADER_H

#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <map>
#include <algorithm>

// OpenCV for image processing (controlled by USE_OPENCV cmake option)
// #ifdef USE_OPENCV
#include <opencv2/opencv.hpp>
// #endif

// Boost filesystem for cross-platform file operations
#include <boost/filesystem.hpp>

// Linux filesystem operations
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

// Utility functions for filesystem operations
// Using boost filesystem for robust cross-platform file operations

inline bool file_exists(const std::string& path) {
    boost::filesystem::path p(path);
    return boost::filesystem::exists(p);
}

inline bool is_directory(const std::string& path) {
    boost::filesystem::path p(path);
    return boost::filesystem::is_directory(p);
}

inline bool is_regular_file(const std::string& path) {
    boost::filesystem::path p(path);
    return boost::filesystem::is_regular_file(p);
}

// Boost absolute path
inline std::string absolute_path(const std::string& path) {
    boost::filesystem::path p(path);
    return boost::filesystem::absolute(p).string();
}

// Path joining utility using boost
inline std::string join_path(const std::string& path1, const std::string& path2) {
    boost::filesystem::path p1(path1);
    boost::filesystem::path p2(path2);
    return (p1 / p2).string();
}

// Get file extension using boost
inline std::string get_file_extension(const std::string& file_path) {
    boost::filesystem::path p(file_path);
    return p.extension().string();
}

// Get filename without extension using boost
inline std::string get_filename_without_extension(const std::string& file_path) {
    boost::filesystem::path p(file_path);
    return p.stem().string();
}

// Check if filename has specific extension/suffix (from testUtils.hpp pattern)
inline bool check_file_extension(const std::string& fileName, const std::string& target = "") {
    if (fileName.empty()) {
        return false;
    }
    
    int nStartPos = fileName.rfind(".");
    if (nStartPos == -1) {
        return false;
    }
 
    std::string strPostFix = fileName.substr(fileName.rfind("."));
    if (target.empty() || strPostFix.find(target) != std::string::npos) {
        return true;
    }
 
    return false;
}

// List directory files with optional extension filter (based on testUtils.hpp getAllFiles)
inline std::vector<std::string> list_directory_files(const std::string& directory_path, const std::string& extension_filter = "") {
    std::vector<std::string> files;
    
    // Check directory existence
    if (!file_exists(directory_path) || !is_directory(directory_path)) {
        return files;
    }

    // Check directory accessibility
    DIR *pDir;
    if(!(pDir = opendir(directory_path.c_str()))) {
        return files;
    }

    // Read files with specific suffix from the folder
    struct dirent* ptr;
    while((ptr = readdir(pDir)) != 0) {
        if (strcmp(ptr->d_name, ".") != 0 && strcmp(ptr->d_name, "..") != 0) {
            std::string filename = std::string(ptr->d_name);
            std::string full_path = join_path(directory_path, filename);
            
            // Only include regular files
            if (is_regular_file(full_path)) {
                if (extension_filter.empty() || check_file_extension(filename, extension_filter)) {
                    files.push_back(filename);
                }
            }
        }   
    }
    
    // Sort files for consistent ordering
    std::sort(files.begin(), files.end());

    // Remember to close the pDir handle
    closedir(pDir);

    return files;
}

/*************************************************************************************************
 * @brief Enhanced data structures for multi-dataset support
 *************************************************************************************************/

// 3D point structure
struct Point3D {
    float x, y, z, intensity;
    
    Point3D() : x(0), y(0), z(0), intensity(0) {}
    Point3D(float x_, float y_, float z_, float i_) : x(x_), y(y_), z(z_), intensity(i_) {}
};

// 3D bounding box structure  
struct BBox3D {
    float x, y, z;  // Center coordinates
    float l, w, h;  // Length, width, height
    float yaw;      // Rotation angle
    float vx, vy;   // Velocity (if available)
    float score;    // Confidence score
    int label;      // Class label
    
    BBox3D() : x(0), y(0), z(0), l(0), w(0), h(0), yaw(0), vx(0), vy(0), score(0), label(-1) {}
};

// Transformation matrix (4x4) using standard array
struct Transform4x4 {
    float data[16];
    
    Transform4x4() {
        memset(data, 0, sizeof(data));
        // Set as identity matrix
        data[0] = data[5] = data[10] = data[15] = 1.0f;
    }
    
    float& operator()(int row, int col) { return data[row * 4 + col]; }
    const float& operator()(int row, int col) const { return data[row * 4 + col]; }
};

// Camera intrinsics matrix (3x3) and distortion parameters
struct CameraParams {
    float intrinsics[9];  // 3x3 matrix stored row-major
    float distortion[5];  // k1, k2, p1, p2, k3
    
    CameraParams() {
        memset(intrinsics, 0, sizeof(intrinsics));
        memset(distortion, 0, sizeof(distortion));
        // Set diagonal to 1 for identity
        intrinsics[0] = intrinsics[4] = intrinsics[8] = 1.0f;
    }
    
    float& K(int row, int col) { return intrinsics[row * 3 + col]; }
    const float& K(int row, int col) const { return intrinsics[row * 3 + col]; }
};

// Image data structure
struct ImageData {
    std::vector<uint8_t> data;
    int width, height, channels;
    bool is_encoded;  // true if data is encoded jpg/png, false if raw pixel data
    
    ImageData() : width(0), height(0), channels(0), is_encoded(false) {}
    
    bool isEmpty() const { return data.empty() || width == 0 || height == 0; }
    size_t dataSize() const { return data.size(); }
};

// Point cloud data
struct PointCloudData {
    std::vector<Point3D> points;
    
    size_t size() const { return points.size(); }
    void clear() { points.clear(); }
    bool isEmpty() const { return points.empty(); }
};

// Dataset configuration
struct DatasetConfig {
    std::string dataset_type;  // "kitti", "pandaset", "dair-v2x-i"
    std::vector<std::string> camera_folders;  // e.g., ["image_2", "image_3"] for pandaset
    std::string pointcloud_folder;  // e.g., "velodyne"
    std::string calib_folder;       // e.g., "calib"
    std::vector<std::string> label_folders;  // e.g., ["label_2", "label_3"] corresponding to cameras
    bool images_are_encoded;        // true if images are stored as encoded bin files
    bool has_multiple_cameras;      // true if dataset has multiple camera sources
    bool use_multiple_cameras;      // true to use all cameras, false to use only first camera
    
    DatasetConfig() : images_are_encoded(false), has_multiple_cameras(false), use_multiple_cameras(false) {}
};

/*************************************************************************************************
 * @brief Enhanced KittiDataLoader with flexible loading strategies
 *************************************************************************************************/
class KittiDataLoader {
private:
    struct DataPaths {
        std::string data_root;
        std::vector<std::string> camera_paths;  // Multiple camera paths
        std::string pointcloud_path;
        std::string calib_path;
        std::vector<std::string> label_paths; // Label paths corresponding to camera_paths
    };
    
    enum class FileType { POINTCLOUD, IMAGE, CALIBRATION, LABEL };
    
    // Configuration and paths
    DatasetConfig config_;
    DataPaths paths_;
    std::string current_sample_id_;
    
    // Cached data for current sample
    PointCloudData cached_pointcloud_;
    std::vector<ImageData> cached_images_;  // Index corresponds to camera_id
    std::map<std::string, Transform4x4> cached_transforms_;  // Transform matrices
    std::vector<CameraParams> cached_camera_params_;  // Camera parameters
    std::vector<BBox3D> cached_ground_truth_;
    
    // Loading status flags
    bool pointcloud_loaded_;
    std::vector<bool> images_loaded_;  // Per-camera loading status
    bool calibration_loaded_;
    bool labels_loaded_;
    
    // Internal helper functions
    bool loadPointCloudFromFile(const std::string& file_path);
    bool loadImageFromFile(const std::string& file_path, int camera_id);
    bool loadCalibrationFromFile(const std::string& file_path);
    bool loadLabelsFromFile(const std::string& file_path);
    
    std::string buildFilePath(const std::string& sample_id, FileType type, int camera_id = 0) const;
    bool fileExists(const std::string& file_path) const;
    void clearCache();
    void initializeCameraArrays();
    
    // File format detection
    bool isEncodedImageFile(const std::string& file_path) const;
    std::vector<std::string> scanSampleIds() const;
    std::vector<std::string> getImageExtensions() const;
    
public:
    explicit KittiDataLoader(const std::string& data_root, const DatasetConfig& config = DatasetConfig());
    ~KittiDataLoader() = default;
    
    // Configuration methods
    bool setDataRoot(const std::string& data_root);
    bool setDatasetConfig(const DatasetConfig& config);
    DatasetConfig getDatasetConfig() const { return config_; }
    
    // Multi-camera control methods
    void enableMultipleCameras(bool enable = true);
    void disableMultipleCameras() { enableMultipleCameras(false); }
    bool isMultipleCamerasEnabled() const { return config_.use_multiple_cameras; }
    bool hasMultipleCameras() const { return config_.has_multiple_cameras; }
    
    // Factory methods for different datasets
    static DatasetConfig createKittiConfig();
    static DatasetConfig createPandasetConfig();
    static DatasetConfig createDairV2XConfig();
    
    // === SAMPLE ID BASED LOADING ===
    bool loadSample(const std::string& sample_id);
    bool loadPointCloud(const std::string& sample_id);
    bool loadImage(const std::string& sample_id, int camera_id = 0);
    bool loadCalibration(const std::string& sample_id);
    bool loadLabels(const std::string& sample_id, int camera_id = 0);  // Support multiple label folders
    
    // Selective loading methods
    bool loadOnlyPointCloud(const std::string& sample_id);
    bool loadOnlyImage(const std::string& sample_id, int camera_id = 0);
    bool loadOnlyCalibration(const std::string& sample_id);
    bool loadOnlyLabels(const std::string& sample_id, int camera_id = 0);  // Support multiple label folders
    
    // === FILE PATH BASED LOADING ===
    bool loadPointCloudFromPath(const std::string& file_path);
    bool loadImageFromPath(const std::string& file_path, int camera_id = 0);
    bool loadCalibrationFromPath(const std::string& file_path);
    bool loadLabelsFromPath(const std::string& file_path);
    
    // === DATA ACCESS METHODS ===
    PointCloudData getPointCloud() const { return cached_pointcloud_; }
    ImageData getImage(int camera_id = 0) const;
    Transform4x4 getTransform(const std::string& transform_name) const;
    CameraParams getCameraParams(int camera_id = 0) const;
    std::vector<BBox3D> getGroundTruthBoxes() const { return cached_ground_truth_; }
    
    // === SAMPLE MANAGEMENT ===
    std::vector<std::string> getSampleList() const;
    size_t getSampleCount() const;
    bool hasSample(const std::string& sample_id) const;
    bool isValid() const;
    std::string getCurrentSampleId() const { return current_sample_id_; }
    
    // === STATUS CHECKING ===
    bool isPointCloudLoaded() const { return pointcloud_loaded_; }
    bool isImageLoaded(int camera_id = 0) const;
    bool isCalibrationLoaded() const { return calibration_loaded_; }
    bool areLabelsLoaded() const { return labels_loaded_; }
    
    // === CAMERA MANAGEMENT ===
    int getCameraCount() const { return static_cast<int>(config_.camera_folders.size()); }
    std::vector<std::string> getCameraFolders() const { return config_.camera_folders; }
    
    // === UTILITY METHODS ===
    void printLoadingStatus() const;
    void printDatasetInfo() const;
};

/*************************************************************************************************
 * @brief Utility functions
 *************************************************************************************************/
namespace KittiLoaderUtils {
    // Log functions using standard output
    void logInfo(const std::string& message);
    void logWarning(const std::string& message);
    void logError(const std::string& message);
    
    // File path utilities (delegating to global inline functions)
    std::string getFileExtension(const std::string& file_path);
    std::string getFileNameWithoutExtension(const std::string& file_path);
    std::string joinPath(const std::string& path1, const std::string& path2);
    
    // Additional file system utilities
    inline bool fileExists(const std::string& path) { return file_exists(path); }
    inline bool isDirectory(const std::string& path) { return is_directory(path); }
    inline bool isRegularFile(const std::string& path) { return is_regular_file(path); }
    inline std::string absolutePath(const std::string& path) { return absolute_path(path); }
    inline std::vector<std::string> listDirectoryFiles(const std::string& path, const std::string& ext = "") { 
        return list_directory_files(path, ext); 
    }
    
    // Enhanced file operations (based on testUtils.hpp patterns)
    inline bool checkFileExtension(const std::string& fileName, const std::string& target = "") {
        return check_file_extension(fileName, target);
    }
    
    // Matrix utilities
    void printMatrix3x3(const float* matrix, const std::string& name = "Matrix");
    void printMatrix4x4(const float* matrix, const std::string& name = "Matrix");
    Transform4x4 multiplyTransforms(const Transform4x4& t1, const Transform4x4& t2);
    Transform4x4 invertTransform(const Transform4x4& transform);
}

#endif // ENHANCED_KITTI_LOADER_H
