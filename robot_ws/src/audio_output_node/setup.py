from setuptools import find_packages, setup

package_name = "audio_output_node"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="James Coles-Nash",
    maintainer_email="mail@jcnash.com",
    description="Plays /tts/response WAVs through the I2S speaker via aplay.",
    license="Proprietary",
    tests_require=["pytest"],
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            f"player_node = {package_name}.player_node:main",
        ],
    },
)
