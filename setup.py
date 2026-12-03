from setuptools import setup

package = "f1tenth_racing"

setup(
    name=package,
    version="1.0.0",
    packages=[package],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package]),
        ("share/" + package, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="team",
    maintainer_email="team@example.com",
    description="F1TENTH Stage 3 racing controller: maps the track in practice, min-curvature raceline, dynamic-bicycle MPPI",
    license="MIT",
    entry_points={"console_scripts": ["controller = f1tenth_racing.controller:main"]},
)
