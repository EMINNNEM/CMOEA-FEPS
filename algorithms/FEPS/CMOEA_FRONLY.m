classdef CMOEA_FRONLY < ALGORITHM
% <2025> <multi/many> <real/binary/permutation><constrained/none>
% Ablation variant A3 of FEPS (CMOEA): the multi-signal closed-loop rule of
% eq. (7) is replaced by a SINGLE-SIGNAL size rule that only uses the
% feasible ratio FR of the main population (a rule defined by the authors
% for this ablation, see the paper's ablation section):
%   temp = ceil(N * (1 - FR)),  clamped to [5, N]
%   size = ceil(0.7*size + 0.3*temp)
% The warm-up (first 20 generations, no size update) is kept identical.
% Everything else is identical to CMOEA.m.

    methods
        function main(Algorithm,Problem)
            %% Parameter setting
            Ns = floor(Problem.N/3);
            %% Generate random population
            Population = Problem.Initialization();
            EP  = Population(1:ceil(Problem.N/2));
            DP  = [];
            MP = Population;
            Offspring = Population;
            zmin      = min(Population.objs,[],1);

            gen = 1;
            last_gen = 20;
            FR = sum(sum(max(MP.cons,0),2)==0)/length(MP);
            CR = 0;
            size = Problem.N;

            %% Optimization
            while Algorithm.NotTerminated(MP)

                zmin = min(zmin, min(Offspring.objs, [], 1) - 1e-6);

                FR = sum(sum(max(MP.cons,0),2)==0)/length(MP);
                if gen > last_gen
                    % [ABLATION A3] single-signal (FR only) size rule
                    temp = ceil(Problem.N*(1-FR));
                    if temp < 5
                        temp = 5;
                    elseif temp > Problem.N
                        temp = Problem.N;
                    end
                    size = ceil(size*0.7+temp*0.3);
                end

                MP  = Feasibility(MP, Offspring, Problem.N);
                DP   = Diversity(DP, Offspring, zmin, Ns);
                UPop_Off = Offspring(1:size);
                CR = sum(ismember(MP.objs,UPop_Off.objs,"rows")) / length(EP);
                EP   = Forward(EP, Offspring ,size);

                Offspring = GenOff(Problem,EP,DP,MP);
                gen = gen+1;
            end
        end
    end
end
