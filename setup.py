from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'yard_inventory_drone'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Yard Inventory Team',
    maintainer_email='developer@example.com',
    description='Autonomous drone yard inventory package (PX4 + Gazebo + ROS 2 + AprilTag).',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'mission_node = yard_inventory_drone.mission_node:main',
            'perception_node = yard_inventory_drone.perception_node:main',
        ],
    },
)
