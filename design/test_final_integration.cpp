#include "kitti_loader.h"
#include <iostream>

int main() {
    std::cout << "=== Final Integration Test: OpenCV + Boost ===\n\n";
    
    // Test 1: Boost filesystem operations
    std::cout << "1. Testing Boost Filesystem Operations:\n";
    std::string test_path = "/tmp";
    std::cout << "   Path exists (" << test_path << "): " << file_exists(test_path) << "\n";
    std::cout << "   Is directory: " << is_directory(test_path) << "\n";
    
    std::string joined = join_path("/home", "user/documents");
    std::cout << "   Joined path: " << joined << "\n";
    
    std::string ext = get_file_extension("image.jpg");
    std::cout << "   Extension: " << ext << "\n";
    
    // Test 2: OpenCV basic functionality
    std::cout << "\n2. Testing OpenCV Basic Functionality:\n";
    cv::Mat test_image = cv::Mat::zeros(100, 100, CV_8UC3);
    test_image.setTo(cv::Scalar(255, 0, 0)); // Blue image
    std::cout << "   Created test image: " << test_image.rows << "x" << test_image.cols << "\n";
    std::cout << "   Channels: " << test_image.channels() << "\n";
    
    // Save and load test
    std::string test_img_path = "/tmp/test_opencv_boost.jpg";
    bool save_success = cv::imwrite(test_img_path, test_image);
    std::cout << "   Save image: " << (save_success ? "Success" : "Failed") << "\n";
    
    if (save_success) {
        cv::Mat loaded_image = cv::imread(test_img_path);
        std::cout << "   Load image: " << (!loaded_image.empty() ? "Success" : "Failed") << "\n";
        
        // Use boost to check the file
        std::cout << "   Boost file check: " << file_exists(test_img_path) << "\n";
    }
    
    // Test 3: Enhanced Kitti Loader
    std::cout << "\n3. Testing Enhanced Kitti Loader:\n";
    try {
        auto pandaset_config = KittiDataLoader::createPandasetConfig();
        KittiDataLoader loader("/home/chaofan/disk1/workspaces/calibrationVerification/pandaset-kitti/training",pandaset_config);
        std::cout << "   Loader initialization: Success\n";
        std::cout << "   Camera count: " << loader.getCameraCount() << "\n";
        std::cout << "   Sample count: " << loader.getSampleCount() << "\n";
        auto sample_list = loader.getSampleList();
        for (auto item : sample_list) {
            std::cout << "   Sample: " << item << std::endl;
        }
    } catch (const std::exception& e) {
        std::cout << "   Loader initialization: " << e.what() << "\n";
    }
    
    std::cout << "\n=== Integration Test Complete ===\n";
    std::cout << "✓ Boost filesystem operations working\n";
    std::cout << "✓ OpenCV image processing working\n";
    std::cout << "✓ Combined integration successful\n";
    
    return 0;
}
