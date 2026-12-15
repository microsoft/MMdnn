#----------------------------------------------------------------------------------------------
#  Copyright (c) Microsoft Corporation. All rights reserved.
#  Licensed under the MIT License. See License.txt in the project root for license information.
#----------------------------------------------------------------------------------------------

import keyword
import re

import mmdnn.conversion.common.IR.graph_pb2 as graph_pb2
from mmdnn.conversion.common.utils import *
from mmdnn.conversion.common.IR.graph_pb2 import TensorShape, AttrValue
from mmdnn.conversion.common.DataStructure.graph import Graph, GraphNode


_NODE_NAME = r'[A-Za-z0-9_./\[\]-]+'
_NODE_NAME_PATTERN = re.compile(_NODE_NAME)
_INPUT_NAME_PATTERN = re.compile(_NODE_NAME + r'(?::(?:0|[1-9][0-9]*))?')
_SCOPE_PATTERN = re.compile(rb'[A-Za-z0-9_/]*')
_ATTRIBUTE_TOKEN = re.compile(rb'[A-Za-z0-9_]*')


def _validate_codegen_fields(layer):
    # Legacy emitters interpolate names, scopes, and string attributes into Python source.
    if not _NODE_NAME_PATTERN.fullmatch(layer.name):
        raise ValueError('Invalid IR node name for code generation: {!r}'.format(layer.name))

    for edge in layer.input:
        if not _INPUT_NAME_PATTERN.fullmatch(edge):
            raise ValueError('Invalid IR input reference for code generation: {!r}'.format(edge))

    for key, attr in layer.attr.items():
        field = attr.WhichOneof('value')
        if key == 'scope':
            if (field != 's') or not _SCOPE_PATTERN.fullmatch(attr.s):
                raise ValueError('Invalid IR scope for code generation on node {!r}'.format(layer.name))
        elif field == 's' and not _ATTRIBUTE_TOKEN.fullmatch(attr.s):
            raise ValueError('Invalid IR token in attribute {!r} on node {!r}'.format(key, layer.name))
        elif field == 'list' and any(not _ATTRIBUTE_TOKEN.fullmatch(value) for value in attr.list.s):
            raise ValueError('Invalid IR token in attribute {!r} on node {!r}'.format(key, layer.name))


def load_protobuf_from_file(container, filename):
    with open(filename, 'rb') as fin:
        file_content = fin.read()

    # First try to read it as a binary file.
    try:
        container.ParseFromString(file_content)
        print("Parse file [%s] with binary format successfully." % (filename))
        return container

    except Exception as e:  # pylint: disable=broad-except
        print ("Info: Trying to parse file [%s] with binary format but failed with error [%s]." % (filename, str(e)))

    # Next try to read it as a text file.
    try:
        from google.protobuf import text_format
        text_format.Parse(file_content.decode('UTF-8'), container, allow_unknown_extension=True)
        print("Parse file [%s] with text format successfully." % (filename))
    except text_format.ParseError as e:
        raise IOError("Cannot parse file %s: %s." % (filename, str(e)))

    return container


class IRGraphNode(GraphNode):

    @staticmethod
    def replace_scope(name):
        return name.replace('/', '_')

    @property
    def IR_layer(self):
        return self.layer

    @property
    def name(self):
        return self.layer.name

    @property
    def type(self):
        return self.layer.op

    def set_attrs(self, attrs):
        assign_IRnode_values(self.layer, attrs)


    def get_attr(self, name, default_value = None):
        if name in self.layer.attr:
            attr = self.layer.attr[name]
            field = attr.WhichOneof('value')
            val = getattr(attr, field) if field else default_value
            if not val:
                return val
            if isinstance(val, AttrValue.ListValue):
                if val.ListFields():
                    return list(val.ListFields()[0][1])
                else:
                    return val.ListFields()
            else:
                return val.decode('utf-8') if isinstance(val, bytes) else val
        else:
            return default_value


class IRGraph(Graph):

    @staticmethod
    def shapeToStr(tensor_shape, keep_minus_one = False):
        ret = ""
        first = True
        for e in tensor_shape.dim:
            if e.size != -1 or keep_minus_one:
                if first == False:
                    ret += ", "
                ret += str(e.size)
                first = False
        return ret


    def __init__(self, filename):
        model = graph_pb2.GraphDef()
        load_protobuf_from_file(model, filename)
        super(IRGraph, self).__init__(model)


    def filter_node(self):
        self.layer_map = dict(filter(lambda layer: layer[1].in_edges or layer[1].out_edges, self.layer_map.items()))


    def build(self, *, emitting_python=False):
        variable_names = set()
        for layer in self.model.node:
            node = IRGraphNode(layer)
            if emitting_python:
                _validate_codegen_fields(layer)
                variable_name = node.variable_name
                if (not variable_name.isidentifier()) or keyword.iskeyword(variable_name):
                    raise ValueError('IR node {!r} does not map to a Python identifier.'.format(layer.name))
                if variable_name in variable_names:
                    raise ValueError('Conflicting Python identifier {!r} for IR node {!r}.'.format(variable_name, layer.name))
                variable_names.add(variable_name)
            self.layer_map[layer.name] = node
            self.layer_name_map[layer.name] = layer.name

        for i, layer in enumerate(self.model.node):
            for pred in layer.input:
                self._make_connection(pred, layer.name)

        self.filter_node()
        super(IRGraph, self).build()
        self.input_layers = list(filter(lambda x: self.layer_map[x].type != 'Constant', self.input_layers))


    def rebuild(self):
        self.input_layers.clear()
        self.output_layers.clear()
        self.topological_sort.clear()
        self.filter_node()
        super(IRGraph, self).build()
        self.input_layers = list(filter(lambda x: self.layer_map[x].type != 'Constant', self.input_layers))


    def clear_out_scope_node(self):

        def _clear_list_out_scope(list_):
            for idx in range(len(list_) -1, -1, -1):
                node = self.get_node(list_[idx])
                if node.type != 'Scope' and node.get_attr('scope'):
                    del list_[idx]

        _clear_list_out_scope(self.input_layers)
        _clear_list_out_scope(self.topological_sort)
        _clear_list_out_scope(self.output_layers)

