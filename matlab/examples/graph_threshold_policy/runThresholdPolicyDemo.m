%RUNTHRESHOLDPOLICYDEMO  ACC 2019 examples: threshold-based policies on graphs, optimised with IPA.
%
%   example = 'two'     the paper's one-agent, two-node example (A/B = 0.3): the optimal
%                       diagonal thresholds are 0 (Theorem 1)
%             'three'   one agent, three nodes (an extension of the previous one)
%             'square'  one agent, four nodes on a square (the paper reports J = 36.20)
%             'five'    two agents, five nodes, the paper's initial thresholds: the diagonal
%                       does not go to 0
%
%   Run `setup` once first.  Optional variables before running:
%   example ('two'), numIter (300), headless (false, skips figures and animation), animate
%   (true), videoFile ('', or e.g. 'run.mp4' to record the animation; MATLAB only).

if ~exist('example', 'var'),   example   = 'two';  end
if ~exist('numIter', 'var'),   numIter   = 300;    end
if ~exist('headless', 'var'),  headless  = false;  end
if ~exist('animate', 'var'),   animate   = true;   end
if ~exist('videoFile', 'var'), videoFile = '';     end

addpath(fileparts(fileparts(fileparts(mfilename('fullpath')))));   % matlab/, for setup.m
setup;
switch example
    case 'two',    P = oneAgentTwoNodeProblem();
    case 'three',  P = oneAgentThreeNodeProblem();
    case 'square', P = oneAgentSquareProblem();
    case 'five',   P = twoAgentFiveNodeProblem();
    otherwise, error('unknown example %s', example);
end
M = P.numNodes;  Na = P.numAgents;
if any(strcmp(example, {'two', 'three'}))        % Theorem 1 setting: only the diagonal matters
    initial = [3 2 1];
    theta0 = diag(initial(1:M));
elseif strcmp(example, 'five')                   % the initial thresholds listed in the paper
    theta0 = twoAgentFiveNodeInitialThresholds();
else                                             % not listed in the paper for this example: a fixed pattern
    [jj, ii] = meshgrid(0:M-1, 0:M-1);
    theta0 = 1.03 + 2.3 * mod(3 * ii + 5 * jj, 11);
end
step = 1;  if strcmp(example, 'five'), step = 2; end
[theta, hist] = optimizeThresholds(P, theta0, struct('iter', numIter, 'step', step, 'alpha', 0.3));
out = runThreshold(P, theta, struct('trace', ~headless, 'gradient', false));
hist(end+1) = out.J;  % Include the last update.
fprintf('J: %.3f -> %.3f   (best %.3f)\n', hist(1), hist(end), min(hist));
for a = 1:Na
    fprintf('agent %d diagonal thresholds: %s\n', a, mat2str(round(diag(theta(:, :, a))' * 100) / 100));
end

if ~headless
    figure;
    subplot(1, 2, 1); plot(0:numIter, hist, 'LineWidth', 2);
    xlabel('iteration'); ylabel('cost J'); title(['IPA gradient descent, ' example]);
    subplot(1, 2, 2); plotUncertainty(P, out);
    if animate, animateThreshold(P, out, 0.1, 2, videoFile); end
end
