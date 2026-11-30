from setuptools import setup


with open("README.md") as f:
    readme = f.read()

with open("LICENSE") as f:
    license = f.read()

setup(
    name="vpype-flow-imager",
    version="1.1.0",
    description="Convert images to flow field line art.",
    long_description=readme,
    long_description_content_type="text/markdown",
    author="Jonas Serych",
    url="https://github.com/serycjon/vpype-flow-imager",
    license=license,
    packages=["vpype_flow_imager"],
    install_requires=[
        'click',
        'vpype>=1.10,<2.0',
        'opencv-python-headless',  # headless not to conflict with QT versions in vpype show
        'tqdm',
        'scikit-image',
        'scipy',
        'pillow',
    ],
    extras_require={
        "all": ['hnswlib>=0.5.0', 'numba'],
        # compiled tracer, ~4x faster; used automatically when installed
        "fast": ['numba'],
        # opensimplex is only the reference the vectorised noise is tested against
        "test": ['pytest', 'opensimplex>=0.4,<0.5'],
    },
    entry_points='''
            [vpype.plugins]
            vpype_flow_imager=vpype_flow_imager.cli:vpype_flow_imager
            spiral_img=vpype_flow_imager.cli:spiral_img
            tsp_img=vpype_flow_imager.cli:tsp_img
            squiggle_img=vpype_flow_imager.cli:squiggle_img
            circles_img=vpype_flow_imager.cli:circles_img
            waves_img=vpype_flow_imager.cli:waves_img
            halftone_img=vpype_flow_imager.cli:halftone_img
            hilbert_img=vpype_flow_imager.cli:hilbert_img
        ''',
)
