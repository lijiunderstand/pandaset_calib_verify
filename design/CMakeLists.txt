# CMakeLists.txt for Enhanced Kitti Loader v2

cmake_minimum_required(VERSION 3.10)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(EnhancedKittiLoaderV2 VERSION 1.0.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Set compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")

# Set build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Set optimization flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")

# Find required packages
find_package(Boost REQUIRED COMPONENTS filesystem system)

# Build options
option(BUILD_TESTS "Build test executables" ON)

# OpenCV support - try to find it automatically
option(USE_OPENCV "Enable OpenCV support" ON)
if(USE_OPENCV)
    # Try multiple approaches to find OpenCV
    find_package(OpenCV QUIET)
    
    # If not found, try with specific names
    if(NOT OpenCV_FOUND)
        find_package(opencv QUIET)
    endif()
    
    # Try pkg-config as fallback
    if(NOT OpenCV_FOUND)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(OpenCV QUIET opencv4)
            if(NOT OpenCV_FOUND)
                pkg_check_modules(OpenCV QUIET opencv)
            endif()
        endif()
    endif()
    
    if(OpenCV_FOUND)
        message(STATUS "OpenCV found: ${OpenCV_VERSION}")
        add_definitions(-DUSE_OPENCV)
        
        # Set OpenCV variables if using pkg-config
        if(NOT TARGET opencv_core AND OpenCV_LIBRARIES)
            set(OpenCV_LIBS ${OpenCV_LIBRARIES})
            set(OpenCV_INCLUDE_DIRS ${OpenCV_INCLUDE_DIRS})
        else()
            set(OpenCV_LIBS ${OpenCV_LIBS})
        endif()
        
    else()
        message(WARNING "OpenCV not found, disabling OpenCV support")
        message(STATUS "  Try installing: sudo apt-get install libopencv-dev")
        message(STATUS "  Or specify path: cmake -DOpenCV_DIR=/path/to/opencv ..")
        set(USE_OPENCV OFF)
    endif()
endif()

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${Boost_INCLUDE_DIRS})

# Source files
set(SOURCES
    kitti_loader.cpp
)

# Header files
set(HEADERS
    kitti_loader.h
)

# Create library
add_library(enhanced_kitti_loader STATIC ${SOURCES} ${HEADERS})

# Link libraries to the library target
target_link_libraries(enhanced_kitti_loader 
    ${Boost_LIBRARIES}
)

# Add OpenCV support if found
if(USE_OPENCV AND OpenCV_FOUND)
    # Handle different OpenCV discovery methods
    if(TARGET opencv_core)
        # Modern CMake targets (OpenCV 4.x)
        target_link_libraries(enhanced_kitti_loader opencv_core opencv_imgproc opencv_imgcodecs opencv_highgui)
    elseif(OpenCV_LIBS)
        # CMake variables
        target_link_libraries(enhanced_kitti_loader ${OpenCV_LIBS})
    elseif(OpenCV_LIBRARIES)
        # pkg-config variables
        target_link_libraries(enhanced_kitti_loader ${OpenCV_LIBRARIES})
    endif()
    
    # Add include directories
    if(OpenCV_INCLUDE_DIRS)
        target_include_directories(enhanced_kitti_loader PRIVATE ${OpenCV_INCLUDE_DIRS})
    endif()
    
    # Add compile definitions
    target_compile_definitions(enhanced_kitti_loader PRIVATE USE_OPENCV)
    
    message(STATUS "Enhanced Kitti Loader: OpenCV support enabled")
else()
    message(STATUS "Enhanced Kitti Loader: OpenCV support disabled")
endif()

# Custom targets for test data management
add_custom_target(setup-test-data
    COMMAND ${CMAKE_COMMAND} -E make_directory /tmp/test_data/velodyne
    COMMAND ${CMAKE_COMMAND} -E make_directory /tmp/test_data/image_2
    COMMAND ${CMAKE_COMMAND} -E make_directory /tmp/test_data/calib
    COMMAND ${CMAKE_COMMAND} -E make_directory /tmp/test_data/label_2
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/velodyne/000000.bin
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/velodyne/000001.bin
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/velodyne/000002.bin
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/image_2/000000.png
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/image_2/000001.png
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/image_2/000002.png
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/calib/000000.txt
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/calib/000001.txt
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/calib/000002.txt
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/label_2/000000.txt
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/label_2/000001.txt
    COMMAND ${CMAKE_COMMAND} -E touch /tmp/test_data/label_2/000002.txt
    COMMENT "Creating test data structure in /tmp/test_data"
)

add_custom_target(clean-test-data
    COMMAND ${CMAKE_COMMAND} -E remove_directory /tmp/test_data
    COMMENT "Removing test data structure"
)

# Custom target for running tests
if(BUILD_TESTS)
    add_custom_target(run-tests
        COMMAND test_final_integration
        DEPENDS test_final_integration
        COMMENT "Running final integration tests"
    )
endif()

# Print configuration summary
message(STATUS "=== Enhanced Kitti Loader v2 Configuration ===")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Boost version: ${Boost_VERSION}")
message(STATUS "Boost libraries: ${Boost_LIBRARIES}")
if(USE_OPENCV)
    message(STATUS "OpenCV support: ${OpenCV_FOUND} (version: ${OpenCV_VERSION})")
else()
    message(STATUS "OpenCV support: Disabled")
endif()
message(STATUS "Build tests: ${BUILD_TESTS}")
message(STATUS "============================================")

# Installation rules (optional)
install(TARGETS enhanced_kitti_loader
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(FILES ${HEADERS}
    DESTINATION include
)

if(BUILD_TESTS)
    # Add final integration test
    add_executable(test_final_integration test_final_integration.cpp)
    target_link_libraries(test_final_integration 
        enhanced_kitti_loader 
        ${Boost_LIBRARIES}
    )
    
    if(OpenCV_FOUND)
        target_link_libraries(test_final_integration ${OpenCV_LIBS})
    endif()
    
    # Add multi-camera test
    add_executable(test_multi_camera test_multi_camera.cpp)
    target_link_libraries(test_multi_camera 
        enhanced_kitti_loader 
        ${Boost_LIBRARIES}
    )
    
    if(OpenCV_FOUND)
        target_link_libraries(test_multi_camera ${OpenCV_LIBS})
    endif()
    
    install(TARGETS test_final_integration test_multi_camera
        RUNTIME DESTINATION bin
    )
endif()
