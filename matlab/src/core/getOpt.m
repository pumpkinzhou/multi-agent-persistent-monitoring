function v = getOpt(opts, name, default)
%GETOPT  opts.(name) if the options struct has that field, else default.
if isfield(opts, name), v = opts.(name); else, v = default; end
end
