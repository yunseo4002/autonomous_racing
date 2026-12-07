import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'team_stack'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['tools']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team',
    maintainer_email='team@example.com',
    description='EL final project race stack',
    license='MIT',
    entry_points={
        'console_scripts': [
            'pf_node = team_stack.nodes.pf_node:main',
            'perception_node = team_stack.nodes.perception_node:main',
            'planner_node = team_stack.nodes.planner_node:main',
            'control_node = team_stack.nodes.control_node:main',
        ],
    },
)
