function theta = twoAgentFiveNodeInitialThresholds()
%TWOAGENTFIVENODEINITIALTHRESHOLDS  Initial threshold matrices of the paper's counterexample, 5 x 5 x 2.
theta = zeros(5, 5, 2);
theta(:, :, 1) = [16.34  5.31  5.18  1.74  0.72
                   2.87  1.02 18.56 22.13 24.55
                  23.76  9.93  9.80 23.82  8.49
                  12.05  5.83  4.56 23.28 17.67
                  21.81 21.04 18.59 10.39  9.05];
theta(:, :, 2) = [ 0.88 22.13  3.33 10.81 22.28
                  21.38 22.60 17.45  0.45 22.96
                  16.43  0.26  9.96 17.29  1.83
                  19.14  1.86 22.08 11.74  1.14
                  13.85  6.12  4.53  3.21 10.96];
end
