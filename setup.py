from setuptools import setup, find_packages
setup(
    name='distpinns',
    version='0.1',
    author='Yixiao Qian',
    author_email='yixiaoqian@zju.edu.cn',
    description='Distributed PINNs',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/ReichtumQian/distpinns',
    packages=find_packages(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.10',
    install_requires=[
        'numpy>=1.23',
        'pandas>=1.5',
        'pytorch-lightning>=2.1,<3',
        'scipy>=1.9',
        'torch>=2.1,<3',
    ],
)
