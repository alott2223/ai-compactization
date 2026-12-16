import pytest
import torch
from torch import nn

from compactize.blocks import TensorBlock
from compactize.streaming import Streamer


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(8, 8)
        self.register_buffer("steps", torch.tensor(3, dtype=torch.int64))
        self.register_buffer("scale", torch.tensor(0.5))

    def forward(self, x):
        return torch.tanh(self.linear(x)) * self.scale * self.steps


class Stack(nn.Module):
    def __init__(self, depth=6):
        super().__init__()
        self.layers = nn.ModuleList(Layer() for _ in range(depth))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _storage(tensor):
    return tensor.untyped_storage().data_ptr()


def test_block_packs_every_tensor_into_one_buffer_without_changing_results():
    torch.manual_seed(0)
    layer, x = Layer(), torch.randn(2, 8)
    expected = layer(x)

    block = TensorBlock(layer, device="cpu")

    tensors = [layer.linear.weight, layer.linear.bias, layer.steps, layer.scale]
    assert len({_storage(t) for t in tensors}) == 1
    assert torch.equal(layer(x), expected)
    assert block.nbytes >= sum(t.numel() * t.element_size() for t in tensors)


def test_block_points_at_the_device_copy_only_while_active():
    layer = Layer()
    block = TensorBlock(layer, device="cpu")
    host = _storage(layer.linear.weight)

    block.fetch()
    block.activate()
    assert _storage(layer.linear.weight) != host
    block.release()

    assert _storage(layer.linear.weight) == host
    assert not block.fetched


def test_shared_tensors_are_stored_once():
    class Alias(nn.Module):
        def __init__(self):
            super().__init__()
            shared = torch.ones(1024)
            self.register_buffer("a", shared)
            self.register_buffer("b", shared)

    module = Alias()
    block = TensorBlock(module, device="cpu")

    assert block.nbytes < 2 * 4096
    assert _storage(module.a) == _storage(module.b)


def test_streamed_forward_matches_and_holds_at_most_two_layers():
    torch.manual_seed(0)
    model, x = Stack(), torch.randn(2, 8)
    expected = model(x)

    streamer = Streamer(model.layers, indices=[1, 2, 4, 5], device="cpu", prefetch=1)

    for _ in range(3):
        assert torch.equal(model(x), expected)
    assert streamer.peak_fetched == 2


def test_removing_the_streamer_restores_plain_modules():
    model, x = Stack(), torch.randn(2, 8)
    streamer = Streamer(model.layers, indices=[0, 3], device="cpu")
    expected = model(x)

    streamer.remove()

    assert torch.equal(model(x), expected)
    assert not model.layers[0]._forward_pre_hooks
    assert not model.layers[0]._forward_hooks


def test_a_single_streamed_layer_works():
    model, x = Stack(), torch.randn(2, 8)
    expected = model(x)
    streamer = Streamer(model.layers, indices=[3], device="cpu")

    assert torch.equal(model(x), expected)
    assert torch.equal(model(x), expected)
    assert streamer.peak_fetched == 1


def test_reset_clears_layers_left_behind_by_an_interrupt():
    model, x = Stack(), torch.randn(2, 8)
    streamer = Streamer(model.layers, indices=[1, 2, 4], device="cpu")

    def interrupt(module, args):
        raise KeyboardInterrupt

    handle = model.layers[2].register_forward_pre_hook(interrupt)
    with pytest.raises(KeyboardInterrupt):
        model(x)
    handle.remove()

    streamer.reset()

    assert not any(block.fetched for block in streamer.blocks)


def test_streaming_takes_turns_in_a_fixed_set_of_device_buffers():
    model, x = Stack(), torch.randn(2, 8)
    expected = model(x)
    streamer = Streamer(model.layers, indices=[0, 1, 2, 3, 4, 5], device="cpu", prefetch=1)

    for _ in range(3):
        assert torch.equal(model(x), expected)

    assert streamer.buffers_allocated == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_reused_buffers_are_not_overwritten_while_still_being_read():
    # Big enough that copies and compute overlap: a missing wait would corrupt results.
    torch.manual_seed(0)
    model = nn.Sequential(*(nn.Linear(2048, 2048, bias=False) for _ in range(12))).cuda()
    x = torch.randn(256, 2048, device="cuda")
    with torch.inference_mode():
        expected = model(x)
        streamer = Streamer(model, indices=range(12), device="cuda")
        results = [model(x) for _ in range(5)]
    before = torch.cuda.memory_allocated()

    with torch.inference_mode():
        model(x)

    assert all(torch.equal(result, expected) for result in results)
    assert streamer.buffers_allocated == 2
    assert torch.cuda.memory_allocated() == before
    streamer.remove()
