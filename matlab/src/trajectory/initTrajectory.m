function [theta, W] = initTrajectory(a, b, w0, maxSwitch, pattern, tar)
%INITTRAJECTORY  Initial switching points theta and dwell times W for one agent.
%
%   [theta, W] = initTrajectory(a, b, w0, maxSwitch, pattern, tar)
%
%   pattern 'oscillate': oscillate between b and a (no stopping at targets in
%           between; tar is ignored)
%   pattern 'sweep': sweep through the targets in [a, b] (forth and back), stopping
%           at each target (needs at least 2 targets in [a, b]).  a and b
%           only select the targets, so the sweep starts at the first target
%           in range, not at a.
%   w0:     initial dwell time at every switching point
%   tar:    target positions

if ~(isscalar(maxSwitch) && maxSwitch >= 1 && maxSwitch == fix(maxSwitch))
    error('initTrajectory:badSize', 'maxSwitch must be a positive integer.');
end
theta = zeros(1, maxSwitch);
switch pattern
    case 'oscillate'
        theta(1:2:end) = b;
        theta(2:2:end) = a;
    case 'sweep'
        tar   = tar(tar >= a & tar <= b);
        if numel(tar) < 2
            error('initTrajectory:fewTargets', ...
                  'pattern ''sweep'' needs at least 2 targets in [%g, %g], found %d.', a, b, numel(tar));
        end
        cycle = [tar, fliplr(tar(2:end-1))];     % there-and-back visiting order
        theta = cycle(mod(0:maxSwitch-1, numel(cycle)) + 1);
    otherwise
        error('initTrajectory:badPattern', 'pattern must be ''oscillate'' or ''sweep''');
end
W = w0 * ones(1, maxSwitch);
end
