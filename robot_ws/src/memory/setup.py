from setuptools import find_packages, setup

package_name = "memory"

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
    description="Persistent memory: SQLite facts + sqlite-vec episode embeddings.",
    license="Proprietary",
    tests_require=["pytest"],
    python_requires=">=3.10",
    entry_points={
        "console_scripts": [
            f"memory_service_node = {package_name}.memory_service_node:main",
        ],
    },
)
