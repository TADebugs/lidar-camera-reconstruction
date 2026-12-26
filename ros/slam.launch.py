"""RTAB-Map LiDAR SLAM with the camera's IMU, no screen. Based on rtabmap_examples lidar3d."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration as Arg
from launch_ros.actions import Node

SIM = {"use_sim_time": True}
VOXEL = 0.2
ICP = {
    "frame_id": "velodyne", "qos": 1, "wait_for_transform": 0.2,
    "Icp/PointToPlane": "true", "Icp/Iterations": "10", "Icp/VoxelSize": str(VOXEL),
    "Icp/Epsilon": "0.001", "Icp/PointToPlaneK": "20", "Icp/PointToPlaneRadius": "0",
    "Icp/MaxTranslation": "3", "Icp/MaxCorrespondenceDistance": str(VOXEL * 10),
    "Icp/Strategy": "1", "Icp/OutlierRatio": "0.7",
}
# M2DGR calibration: x y z then quaternion x y z w, for camera axes in the LiDAR frame
MOUNT = ["--x", "0.30456", "--y", "0.00065", "--z", "0.65376",
         "--qx", "-0.5", "--qy", "0.5", "--qz", "-0.5", "--qw", "0.5", "--frame-id", "velodyne"]


ODOM = {
    "odom_frame_id": "icp_odom", "expected_update_rate": 15.0, "approx_sync": False,
    "Odom/ScanKeyFrameThr": "0.4", "OdomF2M/ScanSubtractRadius": str(VOXEL),
    "OdomF2M/ScanMaxSize": "15000", "OdomF2M/BundleAdjustment": "false",
    "Icp/CorrespondenceRatio": "0.01",
}


def generate_launch_description():
    imu, no_imu = IfCondition(Arg("use_imu")), UnlessCondition(Arg("use_imu"))
    tf = lambda child: Node(package="tf2_ros", executable="static_transform_publisher",
                            arguments=MOUNT + ["--child-frame-id", child], parameters=[SIM])
    return LaunchDescription([
        DeclareLaunchArgument("use_imu", default_value="true"),
        DeclareLaunchArgument("db", default_value="/work/results/rtabmap.db"),
        tf("camera_color_optical_frame"), tf("camera_imu_optical_frame"),
        Node(package="imu_filter_madgwick", executable="imu_filter_madgwick_node",
             parameters=[SIM, {"use_mag": False, "publish_tf": False, "world_frame": "enu"}],
             remappings=[("imu/data_raw", "/camera/imu"), ("imu/data", "/imu/data")]),
        Node(package="rtabmap_util", executable="imu_to_tf",
             parameters=[SIM, {"fixed_frame_id": "velodyne_stabilized", "base_frame_id": "velodyne"}],
             remappings=[("imu/data", "/imu/data")]),
        Node(package="rtabmap_util", executable="lidar_deskewing", output="screen", condition=imu,
             parameters=[SIM, {"fixed_frame_id": "velodyne_stabilized", "wait_for_transform": 0.2, "slerp": True}],
             remappings=[("input_cloud", "/velodyne_points")]),
        Node(package="rtabmap_odom", executable="icp_odometry", output="screen",
             condition=imu,
             parameters=[SIM, ICP, ODOM, {"guess_frame_id": "velodyne_stabilized", "wait_imu_to_init": True}],
             remappings=[("odom", "/icp_odom"), ("imu", "/imu/data"), ("scan_cloud", "/velodyne_points/deskewed")]),
        # LiDAR alone: motion guess and deskewing come from the previous movement
        Node(package="rtabmap_odom", executable="icp_odometry", output="screen", condition=no_imu,
             parameters=[SIM, ICP, ODOM, {"deskewing": True}],
             remappings=[("odom", "/icp_odom"), ("imu", "/imu_not_used"), ("scan_cloud", "/velodyne_points")]),
        Node(package="rtabmap_slam", executable="rtabmap", output="screen", arguments=["-d"], condition=imu,
             parameters=[SIM, ICP, {
                 "database_path": Arg("db"), "subscribe_depth": False, "subscribe_rgb": False,
                 "subscribe_scan_cloud": True, "subscribe_odom_info": True, "approx_sync": False,
                 "map_frame_id": "map", "RGBD/ProximityMaxGraphDepth": "0",
                 "RGBD/ProximityPathMaxNeighbors": "1", "RGBD/AngularUpdate": "0.05",
                 "RGBD/LinearUpdate": "0.05", "RGBD/CreateOccupancyGrid": "false",
                 "Mem/NotLinkedNodesKept": "false", "Mem/STMSize": "30", "Reg/Strategy": "1",
                 "Icp/CorrespondenceRatio": "0.2"}],
             remappings=[("odom", "/icp_odom"), ("odom_info", "/odom_info"), ("imu", "/imu/data"),
                         ("scan_cloud", "/velodyne_points/deskewed")]),
    ])
