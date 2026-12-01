#!groovy

@Library('katsdpjenkins@install_pinned_ng') _
katsdp.killOldJobs()

katsdp.setDependencies([
    'ska-sa/katsdpdockerbase/install_pinned_ng',
    'ska-sa/katpoint/master',
    'ska-sa/katdal/master',
    'ska-sa/katsdpimageutils/master',
    'ska-sa/katsdpmodels/master',
    'ska-sa/katsdpsigproc/install_pinned_ng',
    'ska-sa/katsdpservices/master',
    'ska-sa/katsdptelstate/master'])
katsdp.standardBuild(
    cuda: true,
    prepare_timeout: [time: 90, unit: 'MINUTES'],
    test_timeout: [time: 90, unit: 'MINUTES'],
    katsdpdockerbase_ref: 'refs/heads/install_pinned_ng')
katsdp.mail('sdpdev+katsdpimager@ska.ac.za')
