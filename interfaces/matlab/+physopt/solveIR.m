function result = solveIR(jsonText)
%SOLVEIR Compile a JSON string with the installed PhysOpt Python SDK.
compiler = py.importlib.import_module('physopt.ir');
result = jsondecode(char(compiler.solve_json(char(jsonText))));
end
