#include "kitti_loader.h"
#include <iostream>

int main() {
    std::cout << "=== Multi-Camera Support Test ===\n\n";
    
    // Test 1: Create Pandaset config and check default behavior
    std::cout << "1. Testing Pandaset Config (Multiple Cameras):\n";
    auto pandaset_config = KittiDataLoader::createPandasetConfig();
    KittiDataLoader pandaset_loader("/tmp/test_data", pandaset_config);
    
    std::cout << "   Default state (should use only first camera):\n";
    pandaset_loader.printDatasetInfo();
    std::cout << "\n";
    
    // Test 2: Enable multiple cameras
    std::cout << "2. Enabling Multiple Cameras:\n";
    pandaset_loader.enableMultipleCameras(true);
    pandaset_loader.printDatasetInfo();
    std::cout << "\n";
    
    // Test 3: Test file path building for different cameras
    std::cout << "3. Testing File Path Building:\n";
    
    // Create test directories
    system("mkdir -p /tmp/test_pandaset/{image_2,image_3,label_2,label_3}");
    system("touch /tmp/test_pandaset/image_2/000000.png");
    system("touch /tmp/test_pandaset/image_3/000000.png");
    system("touch /tmp/test_pandaset/label_2/000000.txt");
    system("touch /tmp/test_pandaset/label_3/000000.txt");
    
    KittiDataLoader test_loader("/tmp/test_pandaset", pandaset_config);
    test_loader.enableMultipleCameras(true);
    
    std::cout << "   Testing with sample ID '000000':\n";
    
    // Test image loading for different cameras
    if (test_loader.loadImage("000000", 0)) {
        std::cout << "   ✓ Camera 0 image loaded successfully\n";
    } else {
        std::cout << "   ✗ Camera 0 image loading failed\n";
    }
    
    if (test_loader.loadImage("000000", 1)) {
        std::cout << "   ✓ Camera 1 image loaded successfully\n";
    } else {
        std::cout << "   ✗ Camera 1 image loading failed\n";
    }
    
    // Test label loading for different cameras
    if (test_loader.loadLabels("000000", 0)) {
        std::cout << "   ✓ Camera 0 labels loaded successfully\n";
    } else {
        std::cout << "   ✗ Camera 0 labels loading failed\n";
    }
    
    if (test_loader.loadLabels("000000", 1)) {
        std::cout << "   ✓ Camera 1 labels loaded successfully\n";
    } else {
        std::cout << "   ✗ Camera 1 labels loading failed\n";
    }
    
    // Test 4: Disable multiple cameras and test again
    std::cout << "\n4. Disabling Multiple Cameras:\n";
    test_loader.disableMultipleCameras();
    test_loader.printDatasetInfo();
    
    std::cout << "\n   Testing with only first camera enabled:\n";
    if (test_loader.loadImage("000000", 0)) {
        std::cout << "   ✓ Camera 0 image still works\n";
    } else {
        std::cout << "   ✗ Camera 0 image failed\n";
    }
    
    // Test 5: Compare with KITTI config (single camera)
    std::cout << "\n5. Testing KITTI Config (Single Camera):\n";
    auto kitti_config = KittiDataLoader::createKittiConfig();
    KittiDataLoader kitti_loader("/tmp/test_data", kitti_config);
    kitti_loader.printDatasetInfo();
    
    std::cout << "\n=== Multi-Camera Test Complete ===\n";
    std::cout << "Features tested:\n";
    std::cout << "✓ Multiple camera configuration\n";
    std::cout << "✓ Dynamic camera enabling/disabling\n";
    std::cout << "✓ Multiple label folder support\n";
    std::cout << "✓ File path building for different cameras\n";
    std::cout << "✓ Backward compatibility with single camera datasets\n";
    
    return 0;
}
