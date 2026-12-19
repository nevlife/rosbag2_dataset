# Copyright 2026 nevlife
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Compile ros2msg definitions into XCDR1 buffer decoders."""

from functools import lru_cache
import itertools
import keyword
import re
import struct

import numpy as np

_PRIMITIVES = {
    'bool': ('?', '?'),
    'byte': ('B', 'u1'),
    'char': ('B', 'u1'),
    'int8': ('b', 'i1'),
    'uint8': ('B', 'u1'),
    'int16': ('h', 'i2'),
    'uint16': ('H', 'u2'),
    'int32': ('i', 'i4'),
    'uint32': ('I', 'u4'),
    'int64': ('q', 'i8'),
    'uint64': ('Q', 'u8'),
    'float32': ('f', 'f4'),
    'float64': ('d', 'f8'),
}
_FIELD = re.compile(r'^(\S+)\s+([a-zA-Z_]\w*)((?:[\s=].*)?)$', re.ASCII)
_TYPE = re.compile(r'^(\w+(?:/\w+)*)(?:<=\d+)?(?:\[(\d*|<=\d+)\])?$')


class Message:
    """Hold decoded fields; numeric arrays retain their original buffer."""

    __slots__ = ()
    _fields = ()

    def to_dict(self):
        """Return plain dictionaries and lists, copying numeric arrays."""

        def convert(value):
            if isinstance(value, Message):
                return value.to_dict()
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, list):
                return [convert(item) for item in value]
            return value

        return {name: convert(getattr(self, name)) for name in self._fields}


def _canonical(name, package=''):
    parts = name.split('/')
    if len(parts) == 1:
        return f'{package}/msg/{name}'
    return f'{parts[0]}/msg/{parts[-1]}'


def _definitions(name, text):
    sections = re.split(r'^={10,}\s*\nMSG:\s*(\S+)\s*\n', text, flags=re.M)
    definitions = {_canonical(name): sections[0]}
    definitions.update(
        {_canonical(sections[i]): sections[i + 1] for i in range(1, len(sections), 2)}
    )
    parsed = {}
    for typename, definition in definitions.items():
        fields = []
        for line in definition.splitlines():
            line = line.split('#', 1)[0].strip()
            if not line:
                continue
            match = _FIELD.fullmatch(line)
            if match is None:
                raise ValueError(f'Invalid ros2msg field: {line!r}')
            token, field, rest = match.groups()
            if rest.lstrip().startswith('='):
                continue
            if keyword.iskeyword(field) or field.startswith('_') or field == 'to_dict':
                raise ValueError(f'Unsupported field name: {field!r}')
            match = _TYPE.fullmatch(token)
            if match is None:
                raise ValueError(f'Unsupported ros2msg type: {token!r}')
            base, array = match.groups()
            if base not in _PRIMITIVES and base not in ('string', 'wstring'):
                base = _canonical(base, typename.split('/')[0])
            fields.append((field, base, array))
        parsed[typename] = fields
    return parsed


def _wstring4(buffer, offset, length, endian):
    units = np.frombuffer(buffer, dtype=endian + 'u4', count=length, offset=offset)
    if length and units.max() > 0xFFFF:
        raise ValueError('wstring unit exceeds 16 bits')
    return units.astype('<u2').tobytes().decode('utf-16-le'), offset + length * 4


def _wstring2(buffer, offset, length, endian):
    if length % 2:
        raise ValueError('Odd number of bytes in wstring')
    units = np.frombuffer(buffer, dtype=endian + 'u2', count=length // 2, offset=offset)
    return units.astype('<u2').tobytes().decode('utf-16-le'), offset + length


@lru_cache(maxsize=128)
def compile_decoder(name, text):
    """Compile both byte orders once for a schema, without importing ROS."""
    definitions = _definitions(name, text)
    ids = {typename: i for i, typename in enumerate(definitions)}
    # RMWs write a wstring in two ways and the bag does not say which: units of 4 bytes with their
    # count, or, rmw_cyclonedds_cpp since Lyrical, units of 2 bytes with the size in bytes.
    bases = {base for fields in definitions.values() for _, base, _ in fields}
    wstrings = (_wstring4, _wstring2) if 'wstring' in bases else (_wstring4,)
    decoders = {'<': [], '>': []}
    for endian, wstring in itertools.product(decoders, wstrings):
        namespace = {'_np': np, '_wstring': wstring}
        lines = []
        for typename, fields in definitions.items():
            ident = ids[typename]
            namespace[f'_cls{ident}'] = type(
                typename.split('/')[-1],
                (Message,),
                {'__slots__': tuple(f[0] for f in fields), '_fields': tuple(f[0] for f in fields)},
            )
            lines.extend([f'def _d{ident}(b, p):', f'    m = _cls{ident}.__new__(_cls{ident})'])

            def emit(code, indent=1):
                lines.append('    ' * indent + code)

            def scalar(base, target, indent):
                if base in _PRIMITIVES:
                    fmt, dtype = _PRIMITIVES[base]
                    size = np.dtype(dtype).itemsize
                    key = '_unpack_' + base
                    namespace[key] = struct.Struct(endian + fmt).unpack_from
                    emit(f'p = (p + {size - 1}) & -{size}', indent)
                    if base == 'byte':
                        emit(f'{target} = bytes(b[p:p + 1])', indent)
                    else:
                        emit(f'{target} = {key}(b, p)[0]', indent)
                    emit(f'p += {size}', indent)
                elif base in ('string', 'wstring'):
                    namespace['_u32'] = struct.Struct(endian + 'I').unpack_from
                    emit('p = (p + 3) & -4', indent)
                    emit('length = _u32(b, p)[0]', indent)
                    emit('p += 4', indent)
                    if base == 'string':
                        emit(f'{target} = bytes(b[p:p + length - 1]).decode("utf-8")', indent)
                        emit('p += length', indent)
                    else:
                        emit(f'{target}, p = _wstring(b, p, length, {endian!r})', indent)
                else:
                    if base not in ids:
                        raise ValueError(f'Missing dependent ros2msg definition: {base}')
                    emit(f'{target}, p = _d{ids[base]}(b, p)', indent)

            for field, base, array in fields:
                target = f'm.{field}'
                if array is None:
                    scalar(base, target, 1)
                    continue
                if array == '' or array.startswith('<='):
                    namespace['_u32'] = struct.Struct(endian + 'I').unpack_from
                    emit('p = (p + 3) & -4')
                    emit('n = _u32(b, p)[0]')
                    emit('p += 4')
                else:
                    emit(f'n = {int(array)}')
                if base in _PRIMITIVES:
                    dtype = np.dtype(endian + _PRIMITIVES[base][1])
                    size = dtype.itemsize
                    key = '_dtype_' + base
                    namespace[key] = dtype
                    # Empty sequences do not introduce element alignment in CDR.
                    emit('if n:')
                    emit(f'p = (p + {size - 1}) & -{size}', 2)
                    emit(f'{target} = _np.frombuffer(b, {key}, n, p)')
                    emit(f'{target}.flags.writeable = False')
                    emit(f'p += n * {size}')
                else:
                    # Each element takes at least one byte, so n cannot exceed the rest.
                    emit('if n > len(b) - p:')
                    emit('raise ValueError("Truncated CDR payload")', 2)
                    emit(f'{target} = []')
                    emit('for _ in range(n):')
                    scalar(base, 'value', 2)
                    emit(f'{target}.append(value)', 2)
            if not fields:
                emit('p += 1')
            emit('return m, p')
        exec(compile('\n'.join(lines), '<ros2msg decoder>', 'exec'), namespace)
        decoders[endian].append(namespace[f'_d{ids[_canonical(name)]}'])

    def decode_with(decoder, buffer):
        try:
            message, end = decoder(buffer, 0)
        except (struct.error, OverflowError) as error:
            raise ValueError('Truncated CDR payload') from error
        except RecursionError as error:
            raise ValueError(f'CDR message {name} nests too deeply') from error
        if end > len(buffer):
            raise ValueError('Truncated CDR payload')
        return message, end

    def decode(payload):
        if len(payload) < 4 or bytes(payload[:2]) not in (b'\x00\x00', b'\x00\x01'):
            raise ValueError('Expected XCDR1 plain CDR encapsulation (CDR_BE or CDR_LE)')
        buffer = memoryview(payload).toreadonly()[4:]
        first, *others = decoders['<' if payload[1] == 1 else '>']
        if not others:
            return decode_with(first, buffer)[0]
        # The right layout ends at the end of the payload, up to its padding.
        fallback = failure = None
        for decoder in (first, *others):
            try:
                message, end = decode_with(decoder, buffer)
            except ValueError as error:
                failure = failure or error
                continue
            if len(buffer) - end < 4:
                return message
            fallback = message if fallback is None else fallback
        if fallback is None:
            raise failure
        return fallback

    return decode
