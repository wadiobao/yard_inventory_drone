from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'yard_inventory_drone'

setup(
    name=package_name,
    version='0.2.0',
    packages=find_packages(exclude=['test', 'tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'config', 'v0_demo'), glob('config/v0_demo/*.yaml')),
        (os.path.join('share', package_name, 'config', 'v0_sdf'), glob('config/v0_sdf/*.yaml')),
        (
            os.path.join('share', package_name, 'worlds'),
            glob('yard_inventory_drone/worlds/*.sdf') + glob('yard_inventory_drone/worlds/*.csv'),
        ),
        (
            os.path.join('share', package_name, 'worlds', 'textures'),
            glob('yard_inventory_drone/worlds/textures/*.png'),
        ),
        (
            os.path.join('share', package_name, 'worlds', 'models', 'xanhsm_vfe34', 'meshes'),
            glob('yard_inventory_drone/worlds/models/xanhsm_vfe34/meshes/*.obj'),
        ),
    ],
    install_requires=['setuptools', 'PyYAML', 'pydantic'],
    zip_safe=True,
    maintainer='Yard Inventory Team',
    maintainer_email='developer@example.com',
    description='Autonomous drone yard inventory package (v0 pre-mapped route + AprilTag/QR + 6-state reconciliation).',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_node = yard_inventory_drone.mission_node:main',
            'perception_node = yard_inventory_drone.perception_node:main',
            'yard_v0_sim = yard_inventory_drone.core.local_simulator:main',
            'yard_select_evidence = yard_inventory_drone.core.evidence_manager:main',
        ],
    },
)
