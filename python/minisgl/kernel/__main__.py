# =============================================================================
# kernel/__main__.py — IDE 配置生成器
#
# 职责：
#   当以 `python -m minisgl.kernel` 执行时，自动生成 .clangd 配置文件，
#   为 IDE (如 VSCode + clangd 插件) 提供正确的 CUDA/C++ 头文件搜索路径
#   和编译参数，实现内核源码的代码补全和跳转。
# =============================================================================

# 仅允许作为脚本直接运行
assert __name__ == "__main__"


def generate_clangd():
    # 生成 .clangd 配置文件，配置 CUDA 编译所需的头文件路径和编译标志
    import os
    import subprocess

    from minisgl.kernel.utils import DEFAULT_INCLUDE
    from minisgl.utils import init_logger
    from tvm_ffi.libinfo import find_dlpack_include_path, find_include_path

    logger = init_logger(__name__)
    logger.info("Generating .clangd file...")

    # --- 收集所有需要的 include 路径：TVM FFI、DLPack、项目内核头文件 ---
    include_paths = [find_include_path(), find_dlpack_include_path()] + DEFAULT_INCLUDE

    # --- 自动检测当前 GPU 的 compute capability ---
    status = subprocess.run(
        args=["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
        capture_output=True,
        check=True,
    )
    compute_cap = status.stdout.decode("utf-8").strip().split("\n")[0]
    major, minor = compute_cap.split(".")

    # --- 组装 clangd 编译标志 ---
    compile_flags = ",\n    ".join(
        [
            "-xcuda",  # 将源文件当作 CUDA 处理
            f"--cuda-gpu-arch=sm_{major}{minor}",  # 指定目标 GPU 架构
            "-std=c++20",
            "-Wall",
            "-Wextra",
        ]
        + [f"-isystem{path}" for path in include_paths]
    )

    # --- 生成 .clangd 配置内容 ---
    clangd_content = f"""
CompileFlags:
  Add: [
    {compile_flags}
  ]
"""

    # --- 写入文件，如果已存在则仅打印建议内容 ---
    if os.path.exists(".clangd"):
        logger.warning(".clangd file already exists, nothing done.")
        logger.warning(f"suggested content: {clangd_content}")
    else:
        with open(".clangd", "w") as f:
            f.write(clangd_content)
        logger.info(".clangd file generated.")


# 执行配置生成
generate_clangd()
