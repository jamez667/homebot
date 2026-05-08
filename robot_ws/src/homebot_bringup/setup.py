import os
from glob import glob

from setuptools import find_packages, setup

package_name = "homebot_bringup"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "systemd"), glob("systemd/*.service")),
        (os.path.join("share", package_name, "udev"), glob("udev/*.rules")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="James Coles-Nash",
    maintainer_email="mail@jcnash.com",
    description="Top-level launch + systemd + udev for the whole homebot stack.",
    license="Proprietary",
    tests_require=["pytest"],
    python_requires=">=3.10",
    entry_points={"console_scripts": []},
)
