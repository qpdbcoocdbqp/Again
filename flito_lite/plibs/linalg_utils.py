from contextlib import contextmanager


import numpy as np

from packaging import version


import torch

def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    A matmul function with more efficient backward memory usage.

    Pytorch's matmul and bmm use a large amount of memory in backward.
    For example:
    ```
    x = torch.randn(1, 4096, 4096).cuda()
    y = torch.randn(192, 4096, 1).cuda()
    x.requires_grad = True
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        profile_memory=True, record_shapes=True) as prof:
        z1 = torch.matmul(x, y)
        loss = z1.sum()
        loss.backward()
    ```
    print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=10))
    uses 12.00 Gb of memory and 15 ms.

    Whereas
    ```
    with profile(activities=[
        ProfilerActivity.CPU, ProfilerActivity.CUDA],
        profile_memory=True, record_shapes=True) as prof:
        z = torch.einsum('bmn,bno->bmo', x, y)
        loss = z.sum()
        loss.backward()
    ```
    uses 67.00 Mb memory and 918 us.

    Args:
        x:
            (*, m, n)  broadcastable to y
        y:
            (*, n, o)  broadcastable to x

    Returns:
        (*, m, o)
    """
    z = torch.einsum("...mn,...no->...mo", x, y)
    return z


def exp(x: torch.Tensor):
    if isinstance(x, (float, int)):
        return np.exp(x)

    if x.dtype == torch.float or x.dtype == torch.double:
        return x.exp()
    elif x.dtype == torch.half:
        return x.clamp(max=9)
    elif x.dtype == torch.bfloat16:
        return x.clamp(max=30)
    else:
        return x.exp()


def repeat_interleave(input, repeats, dim=None, *, output_size=None):
    """
    A wrapper around PyTorch's repeat_interleave that performs the function in float32 to avoid backprop imprecision.

    Note that even with the higher precision issues can arise. If the batch size is small, consider using a for loop.
    """
    if input.requires_grad:
        with torch.autocast(device_type=input.device.type, enabled=False):
            input = torch.repeat_interleave(input.float(), repeats, dim=dim, output_size=output_size)
    else:
        input = torch.repeat_interleave(input, repeats, dim=dim, output_size=output_size)
    return input


import torch

@contextmanager
def disable_tf32_and_autocast(device_type: str = "cuda"):
    """
    Temporarily disables TF32 and Autocast to force standard FP32 execution.
    Note: You must still manually cast incoming FP16/BF16 tensors to FP32 inside the block.
    """
    # Store the original TF32 states
    if version.parse(torch.__version__) >= version.parse("2.9.0"):
        ori_fp32_precision = torch.backends.fp32_precision
        ori_matmul_fp32_precision = torch.backends.cuda.matmul.fp32_precision
        ori_cudnn_fp32_precision = torch.backends.cudnn.fp32_precision
        ori_cudnn_conv_fp32_precision = torch.backends.cudnn.conv.fp32_precision
        ori_cudnn_rnn_fp32_precision = torch.backends.cudnn.rnn.fp32_precision
    else:
        ori_cudnn_allow_tf32 = torch.backends.cudnn.allow_tf32
        ori_matmul_allow_tf32 = torch.backends.cuda.matmul.allow_tf32

    # disable tf32
    if version.parse(torch.__version__) >= version.parse("2.9.0"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "ieee"
    else:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        # 3. Disable Autocast (nesting PyTorch's built-in context manager)
        with torch.autocast(device_type=device_type, enabled=False):
            yield

    finally:
        # 4. Safely restore the original TF32 states
        # disable tf32
        if version.parse(torch.__version__) >= version.parse("2.9.0"):
            torch.backends.fp32_precision = ori_fp32_precision
            torch.backends.cuda.matmul.fp32_precision = ori_matmul_fp32_precision
            torch.backends.cudnn.fp32_precision = ori_cudnn_fp32_precision
            torch.backends.cudnn.conv.fp32_precision = ori_cudnn_conv_fp32_precision
            torch.backends.cudnn.rnn.fp32_precision = ori_cudnn_rnn_fp32_precision
        else:
            torch.backends.cudnn.allow_tf32 = ori_cudnn_allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = ori_matmul_allow_tf32

