# =============================================================================
# kernel/utils.py — 内核加载工具函数 (Kernel Loading Utilities)
#
# 职责：
#   提供 CUDA/C++ 内核的编译和加载基础设施：
#   - load_aot(): AOT (Ahead-Of-Time) 编译加载，用于 C++/CUDA 源文件
#   - load_jit(): JIT (Just-In-Time) 编译加载，用于内联 CUDA 源码
#   - KernelConfig: 内核启动参数配置 (线程数、占用率、PDL 标志)
#   - make_cpp_args(): 将 Python 参数转为 C++ 模板参数字符串
#   - CppArgList: C++ 模板参数列表的可格式化容器
#
# 编译流程：
#   所有编译均通过 TVM FFI 的 cpp.load / cpp.load_inline 接口完成，
#   支持自动处理 include 路径、编译标志和链接选项。
# =============================================================================
from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING, List, NamedTuple, Tuple, TypeAlias, Union

# --- 类型检查时导入 Module，运行时不引入依赖 ---
if TYPE_CHECKING:
    from tvm_ffi import Module

# --- 内核源码路径和默认编译参数 ---
KERNEL_PATH = pathlib.Path(__file__).parent / "csrc"
DEFAULT_INCLUDE = [str(KERNEL_PATH / "include")]  # 头文件搜索路径
DEFAULT_CFLAGS = ["-std=c++20", "-O3"]  # C++ 编译标志
DEFAULT_CUDA_CFLAGS = ["-std=c++20", "-O3", "--expt-relaxed-constexpr"]  # CUDA 编译标志
DEFAULT_LDFLAGS = []  # 链接标志
CPP_TEMPLATE_TYPE: TypeAlias = Union[int, float, bool]  # C++ 模板参数支持的类型


class CppArgList(list[str]):
    # C++ 模板参数列表，支持逗号分隔的字符串格式化
    # 用于将 Python 参数列表转为 C++ 模板实例化字符串
    # 如 CppArgList(["128", "1", "false"]) -> "128, 1, false"

    def __str__(self) -> str:
        return ", ".join(self)


class KernelConfig(NamedTuple):
    # CUDA 内核启动配置
    # num_threads: 每个 block 的线程数 (如 128, 256, 512)
    # max_occupancy: SM 占用率限制，控制每个 SM 的最大 block 数
    # use_pdl: 是否启用 Programmatic Dependent Launch (PDL) 优化

    num_threads: int
    max_occupancy: int
    use_pdl: bool

    @property
    def template_args(self) -> str:
        # 将配置转为 C++ 模板参数字符串
        pdl = "true" if self.use_pdl else "false"
        return f"{self.num_threads},{self.max_occupancy},{pdl}"


def _make_name(*args: str) -> str:
    # 生成内核模块名称，格式：minisgl__arg1_arg2_...
    return "minisgl__" + "_".join(str(arg) for arg in args)


def _make_wrapper(tup: Tuple[str, str]) -> str:
    # 生成 TVM FFI 导出函数声明
    # tup: (export_name, kernel_name) 元组，如 ("launch", "IndexKernel<128,1,false>::run")
    # Returns: TVM_FFI_DLL_EXPORT_TYPED_FUNC 宏调用字符串
    export_name, kernel_name = tup
    return f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({export_name}, ({kernel_name}));"


def make_cpp_args(*args: CPP_TEMPLATE_TYPE) -> CppArgList:
    # 将 Python 参数转为 C++ 模板参数列表
    # 支持 int、float、bool 类型：
    #   bool -> "true" / "false"
    #   int/float -> 字符串表示

    def _convert(arg: CPP_TEMPLATE_TYPE) -> str:
        if isinstance(arg, bool):
            return "true" if arg else "false"
        if isinstance(arg, (int, float)):
            return str(arg)
        raise TypeError(f"Unsupported argument type for cpp template: {type(arg)}")

    return CppArgList(_convert(arg) for arg in args)


def load_aot(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    build_directory: str | None = None,
) -> Module:
    # AOT 编译加载 C++/CUDA 源文件
    # 用于加载 csrc/src/ 目录下的 C++/CUDA 源文件，由 TVM FFI 负责编译和缓存
    # 适用于不需要模板参数的内核 (如 radix.cpp, tensor.cpp, pynccl.cu)
    # Args:
    #   *args: 用于生成模块名称的标识符
    #   cpp_files: 要编译的 C++ 文件名列表 (相对于 csrc/src/)
    #   cuda_files: 要编译的 CUDA 文件名列表 (相对于 csrc/src/)
    #   extra_cflags: 额外的 C++ 编译标志
    #   extra_cuda_cflags: 额外的 CUDA 编译标志
    #   extra_ldflags: 额外的链接标志 (如 ["-lnccl"])
    #   extra_include_paths: 额外的头文件搜索路径
    #   build_directory: 自定义构建目录
    from tvm_ffi.cpp import load

    cpp_files = cpp_files or []
    cuda_files = cuda_files or []
    extra_cflags = extra_cflags or []
    extra_cuda_cflags = extra_cuda_cflags or []
    extra_ldflags = extra_ldflags or []
    extra_include_paths = extra_include_paths or []

    # --- 将相对文件名解析为绝对路径 ---
    cpp_files = [str((KERNEL_PATH / "src" / f).resolve()) for f in cpp_files]
    cuda_files = [str((KERNEL_PATH / "src" / f).resolve()) for f in cuda_files]

    return load(
        _make_name(*args),
        cpp_files=cpp_files,
        cuda_files=cuda_files,
        extra_cflags=DEFAULT_CFLAGS + extra_cflags,
        extra_cuda_cflags=DEFAULT_CUDA_CFLAGS + extra_cuda_cflags,
        extra_ldflags=DEFAULT_LDFLAGS + extra_ldflags,
        extra_include_paths=DEFAULT_INCLUDE + extra_include_paths,
        build_directory=build_directory,
    )


def load_jit(
    *args: str,
    cpp_files: List[str] | None = None,
    cuda_files: List[str] | None = None,
    cpp_wrappers: List[Tuple[str, str]] | None = None,
    cuda_wrappers: List[Tuple[str, str]] | None = None,
    extra_cflags: List[str] | None = None,
    extra_cuda_cflags: List[str] | None = None,
    extra_ldflags: List[str] | None = None,
    extra_include_paths: List[str] | None = None,
    build_directory: str | None = None,
) -> Module:
    # JIT 编译加载内联 CUDA/C++ 源码
    # 用于加载 csrc/jit/ 目录下的 CUDA 源文件，通过 #include 内联方式编译
    # 支持模板参数，适用于 index.cu、store.cu 等需要编译期常量的内核
    # 工作流程：
    #   1. 读取 csrc/jit/ 下的 .cu 源文件
    #   2. 生成 #include 指令和 TVM FFI 导出声明
    #   3. 通过 load_inline 一次性编译为动态库
    # Args:
    #   *args: 用于生成模块名称的标识符 (通常包含模板参数)
    #   cpp_files: 要内联的 C++ 文件名列表 (相对于 csrc/jit/)
    #   cuda_files: 要内联的 CUDA 文件名列表 (相对于 csrc/jit/)
    #   cpp_wrappers: C++ 导出函数声明列表 [(export_name, kernel_name), ...]
    #   cuda_wrappers: CUDA 导出函数声明列表 [(export_name, kernel_name), ...]
    from tvm_ffi.cpp import load_inline

    cpp_files = cpp_files or []
    cuda_files = cuda_files or []
    cpp_wrappers = cpp_wrappers or []
    cuda_wrappers = cuda_wrappers or []
    extra_cflags = extra_cflags or []
    extra_cuda_cflags = extra_cuda_cflags or []
    extra_ldflags = extra_ldflags or []
    extra_include_paths = extra_include_paths or []

    # --- 生成 C++ 内联源码：#include + 导出声明 ---
    # include cpp files
    cpp_paths = [(KERNEL_PATH / "jit" / f).resolve() for f in cpp_files]
    cpp_sources = [f'#include "{path}"' for path in cpp_paths]
    cpp_sources += [_make_wrapper(tup) for tup in cpp_wrappers]

    # --- 生成 CUDA 内联源码：#include + 导出声明 ---
    # include cuda files
    cuda_paths = [(KERNEL_PATH / "jit" / f).resolve() for f in cuda_files]
    cuda_sources = [f'#include "{path}"' for path in cuda_paths]
    cuda_sources += [_make_wrapper(tup) for tup in cuda_wrappers]

    return load_inline(
        _make_name(*args),
        cpp_sources=cpp_sources,
        cuda_sources=cuda_sources,
        extra_cflags=DEFAULT_CFLAGS + extra_cflags,
        extra_cuda_cflags=DEFAULT_CUDA_CFLAGS + extra_cuda_cflags,
        extra_ldflags=DEFAULT_LDFLAGS + extra_ldflags,
        extra_include_paths=DEFAULT_INCLUDE + extra_include_paths,
        build_directory=build_directory,
    )
