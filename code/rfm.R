suppressMessages({library(mclust);library(jsonlite);library(parallel)})
a<-commandArgs(TRUE);fs<-list.files(a[1],"[.]csv$",full.names=TRUE);fs<-fs[order(file.size(fs))]
one<-function(f){d<-as.matrix(read.csv(f,header=FALSE,skip=as.integer(a[4])));y<-d[,1];X<-d[,-1,drop=FALSE];K<-length(unique(y));t<-Sys.time();set.seed(0)
 r<-tryCatch({m<-Mclust(X,G=K,verbose=FALSE);list(ari=adjustedRandIndex(m$classification,y),model=m$modelName)},error=function(e)list(ari=NA,model=conditionMessage(e)))
 cat(toJSON(c(list(set=sub("[.]csv$","",basename(f)),m="mclust",t=as.numeric(difftime(Sys.time(),t,units="secs"))),r),auto_unbox=TRUE),"\n",file=a[2],append=TRUE)}
invisible(mclapply(fs,one,mc.cores=as.integer(a[3]),mc.preschedule=FALSE))
