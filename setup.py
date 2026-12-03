from setuptools import setup

package = "stage3_mppi"

setup(
    name=package,
    version="0.1.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="team",
    maintainer_email="team@example.com",
    description="Stage 3 controller: LiDAR MPPI, learns the track in practice, races a raceline",
    license="MIT",
    entry_points={"console_scripts": ["controller = stage3_mppi.controller:main"]},
)
