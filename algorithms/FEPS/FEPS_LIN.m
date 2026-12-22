classdef FEPS_LIN < ALGORITHM
    methods
        function main(Algorithm,Problem)
            Ns = floor(Problem.N/3);
            MP = Problem.Initialization();
            EP = MP([]); % Initial Offspring already contains the entire population.
            DP = [];
            Offspring = MP;
            zmin = min(MP.objs,[],1);
            prev = Problem.N;
            while Algorithm.NotTerminated(MP)
                zmin = min(zmin,min(Offspring.objs,[],1)-1e-6);
                n = max(5,round(Problem.N-(Problem.N-5)*Problem.FE/Problem.maxFE));
                MP = Feasibility(MP,Offspring,Problem.N);
                DP = Diversity(DP,Offspring,zmin,Ns);
                EP = Forward(EP,Offspring,n);
                assert(numel(EP)==n && n<=prev,'Expected %d, got %d at FE %d',n,numel(EP),Problem.FE);
                prev = n;
                Offspring = GenOff(Problem,EP,DP,MP);
            end
        end
    end
end

