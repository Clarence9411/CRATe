from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).parent
long_description = (root / "README.md").read_text(encoding="utf-8")
requirements = [
    line.strip()
    for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
    if line.strip() and not line.startswith("#")
]

setup(
    name="crate-rna",
    version="0.1.0",
    author="Weixu Wang, Kang Li, Jiahao Jiang, Shulan Qiu, Weixiong Zhang",
    author_email="weixiong.zhang@polyu.edu.hk",
    description="CRATe / chimGrinder: PU learning-empowered chimeric RNA detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Clarence9411/CRATe",
    project_urls={
        "Bug Tracker": "https://github.com/Clarence9411/CRATe/issues",
        "Source Code": "https://github.com/Clarence9411/CRATe",
    },
    packages=find_packages(include=["CRATe", "CRATe.*", "models", "models.*"]),
    package_data={"models": ["model_config.json", "WEIGHTS.md"]},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "License :: OSI Approved :: GNU General Public License v2 (GPLv2)",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=requirements,
    include_package_data=True,
    zip_safe=False,
)
