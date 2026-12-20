function animateLine(P, runs, dt, frameEvery, videoFile)
%ANIMATELINE  Animate one or more 1-D results, one panel per run.
%
%   animateLine(P, runs, dt, frameEvery, videoFile)
%
%   runs: cell array of structs with fields name, theta, W, s0.  Each panel shows
%   the uncertainty R_i of every target as a bar at its position, the agents as dots
%   with their sensing range as a band, and the running cost J(t) in the title.
%   Defaults: dt 0.02, frameEvery 15.  Give videoFile (e.g. 'line.mp4') to also
%   record it (MATLAB only: needs VideoWriter, not available in Octave).

if nargin < 3, dt = 0.02; end
if nargin < 4, frameEvery = 15; end
if nargin < 5, videoFile = ''; end
if ~isempty(videoFile)
    if ~exist('VideoWriter', 'file')
        error('animateLine:noVideoWriter', 'recording needs VideoWriter (MATLAB); not available here');
    end
    vw = VideoWriter(videoFile, 'MPEG-4');  vw.FrameRate = 25;  open(vw);
end
nr = numel(runs);
sims = cell(1, nr);  top = 0;
for q = 1:nr
    [t, s, R, J] = simulateLine(P, runs{q}.theta, runs{q}.W, runs{q}.s0, dt);
    sims{q} = struct('s', s, 'R', R, 'J', J);
    top = max(top, max(R(:)));
end
top = top * 1.05;
cols = lines(7);
figure;
for k = 1:frameEvery:numel(t)
    clf
    for q = 1:nr
        subplot(nr, 1, q); hold on
        bar(P.tar, sims{q}.R(k, :), 0.2, 'FaceColor', [0.85 0.3 0.1]);
        for j = 1:size(sims{q}.s, 1)
            c = cols(mod(j - 1, 7) + 1, :);
            sj = sims{q}.s(j, k);
            fill([sj - P.r, sj + P.r, sj + P.r, sj - P.r], -0.04 * top * [0 0 1 1], c, ...
                 'FaceAlpha', 0.3, 'EdgeColor', 'none');
            plot(sj, -0.02 * top, '.', 'Color', c, 'MarkerSize', 30);
        end
        xlim([-1 P.L + 1]);  ylim([-0.06 * top, top]);  ylabel('R');
        title(sprintf('%s    t = %.1f   J(t) = %.2f', runs{q}.name, t(k), sims{q}.J(k)));
        hold off
    end
    xlabel('position');
    drawnow
    if ~isempty(videoFile), writeVideo(vw, getframe(gcf)); end
end
if ~isempty(videoFile), close(vw); fprintf('animation saved to %s\n', videoFile); end
end
