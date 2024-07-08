from setuptools import setup, find_packages

setup(
    name='mathgen',
    version='0.1',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'torch',
        'transformers',
        'datasets',
        'langdetect',
        # Add other dependencies as needed
    ],
)