import torch
print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("mem", torch.cuda.mem_get_info())
print("allocated", torch.cuda.memory_allocated() / 1e9, "GB")
