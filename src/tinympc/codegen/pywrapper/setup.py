import os
import platform
import sys
from subprocess import check_call

import pybind11
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name, cmake_args=None):
        Extension.__init__(self, name, sources=[])
        self.cmake_args = cmake_args


class CmdCMakeBuild(build_ext):
    def build_extension(self, ext):
        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        this_dir = os.path.abspath(os.path.dirname(__file__))
        cmake_args = [
            f'-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}',
            f'-DPython_EXECUTABLE={sys.executable}',
            f'-Dpybind11_DIR={pybind11.get_cmake_dir()}',
            '-DTINY_BUILD_PYTHON=ON',
        ]

        cfg = 'Debug' if self.debug else 'Release'

        build_args = ['--config', cfg]
        if platform.system() == "Darwin":
            cmake_args += [f'-DCMAKE_OSX_ARCHITECTURES={platform.machine()}']

        if platform.system() == "Windows":
            cmake_args += ['-G', 'Visual Studio 17 2022']
            cmake_args += ['-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_{}={}'.format(cfg.upper(), extdir)]
            if sys.maxsize > 2 ** 32:
                cmake_args += ['-A', 'x64']
            build_args += ['--', '/m']
        else:
            cmake_args += ['-DCMAKE_BUILD_TYPE=' + cfg]
            build_args += ['--', '-j2']

        os.makedirs(self.build_temp, exist_ok=True)

        if ext.cmake_args is not None:
            cmake_args.extend(ext.cmake_args)

        check_call(['cmake', this_dir] + cmake_args, cwd=self.build_temp)
        check_call(['cmake', '--build', '.'] + build_args, cwd=self.build_temp)


setup(
    name='tiny_codegen_ext',
    author='Sam Schoedel, Khai Nguyen',
    author_email='seschoedel@gmail.com',
    description='TinyMPC python module for generated code',
    license='MIT',
    url="https://tinympc.org/",

    python_requires='>=3.7',
    install_requires=["numpy >= 1.7"],

    ext_modules=[CMakeExtension('tinympcgen')],
    cmdclass={'build_ext': CmdCMakeBuild},
    zip_safe=False
)
